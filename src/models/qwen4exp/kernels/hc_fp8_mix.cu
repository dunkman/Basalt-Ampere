// src/models/qwen4exp/kernels/hc_fp8_mix.cu - the hyper-connection read of a verify window at the 2048-wide shape (hc_lr 256)
// as NInfer's FP8 gated-residual mix chain (Apache-2.0, see THIRD_PARTY_LICENSES), ported verbatim from ninfer
// src/ops/gated_residual/mix/fp8/rtx5090/{fused_prefill.cuh (combine_stream_encode), small.cuh (down_small,
// finish_small_down, grouped_up_kernel), shapes/fused_h2048.cu} and
// mix/fp8/kernel/output.cuh.  The stream route of a few tokens is Basalt's: NInfer's (small_mix.cuh) computes in BF16 on
// CUDA cores, so a token's bits would depend on its window's size.
//
// The matrices are the pack's hc_fp8 copies (E4M3 codes, one BF16 scale a row, rounded once from the checkpoint's BF16).
// The chain at m tokens:
//   m <= 2:   combine_stream_down (the encoded route's combine, codes, down product and SiLU in one kernel) +
//             grouped_up_kernel quantizing the rank vector itself: the same bits as the route below
//   m > 2:    combine_stream_encode (R', the norms, E4M3 codes per K segment, injection dots) + down_small (TMA) +
//             finish_small_down (silu, E4M3 rank vector) + the up product with the fused gate/mix epilogue:
//             grouped_up_kernel in tiles of 16 columns
// Every width takes the same K segments (16 a stream row) and the same up kernel: a token's bits do not depend on its
// window.
//
// Where Basalt's state differs from NInfer's, only the loads and stores at the boundary change: the residual R and
// the block output are FP32 rows (the block output may be the routed experts' combine, formed here), the injection
// coefficients are carried raw (gate 2 sigmoid(inj / 4) applied where read), the norm gain is the FP32 (1 + w), the
// normalized rows the epilogues read are a BF16 copy the combine writes, and the mixed rows are FP32.
#include "basalt/kernels/e4m3.cuh"
#include "basalt/log.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "hc_fp8_mix_internal.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#if BASALT_CUDA_CC >= 89
#include "hc_fp8_mix_io.cuh"
#include "hc_fp8_mix_encoded.cuh"
#include "hc_fp8_mix_up.cuh"
#include "hc_fp8_mix_stream.cuh"

namespace basalt::kernels {
namespace {

// ---- scratch, registry, dispatch ----------------------------------------------------------------------------------

struct Scratch {
    std::uint8_t* codes;   // [m][4H] down activations, then (aliased) [m][R] up activations
    float* controls;       // segment scales, injection partials, then the up scales
    float* partials;
    Bf* normalized;        // [m][4H]
    float* staged;         // [m][4H] (stream route)
};
constexpr std::size_t kCodesBytes = (std::size_t) kMaxColumns * G::kTotal;
constexpr std::size_t kControlBytes = (std::size_t) kMaxColumns * (16 * 5 + 1) * 4;
constexpr std::size_t kPartialBytes = (std::size_t) G::kRank * 16 * kMaxColumns * sizeof(float);   // 16 K segments
constexpr std::size_t kNormalizedBytes = (std::size_t) kMaxColumns * G::kTotal * 2;
constexpr std::size_t kStagedBytes = (std::size_t) 4 * G::kTotal * 4;
constexpr std::size_t kSlotBytes = kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes + kStagedBytes;
constexpr int kSlots = 2;

struct Fp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};
std::mutex g_mu;
std::unordered_map<const void*, Fp8Copy> g_copies;
std::unordered_map<int, char*> g_scratch;   // by device
int g_slot = 0;

// the current device's scratch, allocated with its first copy (the reads may run inside a graph capture)
char* try_scratch_base(bool allocate, int* dev_out = nullptr) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (dev_out != nullptr) *dev_out = dev;
    std::lock_guard<std::mutex> lock(g_mu);
    char*& base = g_scratch[dev];
    if (base == nullptr && allocate && cudaMalloc(&base, kSlots * kSlotBytes) != cudaSuccess) {
        (void) cudaGetLastError();
        base = nullptr;
    }
    return base;
}

char* scratch_base() {
    int dev = 0;
    char* base = try_scratch_base(false, &dev);
    if (base == nullptr) {
        basalt::log::error("basalt", "hc read: no VRAM for the reads' scratch on CUDA%d", dev);
        std::abort();
    }
    return base;
}

Scratch scratch_at(int slot) {
    char* p = scratch_base() + (std::size_t) slot * kSlotBytes;
    Scratch s;
    s.codes = reinterpret_cast<std::uint8_t*>(p);
    s.controls = reinterpret_cast<float*>(p + kCodesBytes);
    s.partials = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes);
    s.normalized = reinterpret_cast<Bf*>(p + kCodesBytes + kControlBytes + kPartialBytes);
    s.staged = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes);
    return s;
}

Scratch scratch() {
    const Scratch s = scratch_at(g_slot);
    g_slot = (g_slot + 1) % kSlots;
    return s;
}

// every window width takes the same K segments (an E4M3 scale per 512 values of a stream row): a token's rounding does
// not depend on the window it is in
template <class F>
decltype(auto) with_segments(int m, F f) {
    if (m <= 80) return f.template operator()<Segment<16, 16>, 16, 4>();
    return f.template operator()<Segment<16, 32>, 64, 2>();
}

template <class F>
decltype(auto) with_mode(Mode m, F&& f) {
    switch (m) {
    case Mode::None: return f.template operator()<Mode::None>();
    case Mode::Block: return f.template operator()<Mode::Block>();
    default: return f.template operator()<Mode::Parts>();
    }
}

struct Read {
    Inputs in;
    Fp8Copy down, up;
    const Bf* inject;    // [4][4H] or null
    float* inject_out;   // [m][4] raw dots
    float* mixed;        // [m][H]
};

// whether the stream route stages R' for the up kernel to copy to R_out
bool stream_stages(const Read& r, Mode mode) { return mode != Mode::None || r.in.R_out != r.in.R; }

void launch_stream_down(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    const int m = r.in.columns;
    const bool stage = stream_stages(r, mode);
    float* values = s.partials;   // [m][R] the SiLU outputs
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<int Columns, bool Inject>() {
            constexpr auto kernel = combine_stream_down<Columns, M, Inject>;
            const int bytes = prepare_shared<stream_down_shared_bytes<Columns>(), kernel, true>();
            // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
            launch_pdl(kernel, dim3(G::kRank / kDownRowsPerCta), dim3(1024), (std::size_t) bytes, stream, r.in,
                       (const std::uint8_t*) r.down.codes, reinterpret_cast<const Bf*>(r.down.scales), r.inject,
                       stage ? s.staged : nullptr, s.normalized, values, r.inject_out);
            FP8_TMA_CUDA_CHECK(cudaGetLastError());
        };
        const auto columns = [&]<bool Inject>() {
            switch (m) {
            case 1: return submit.template operator()<1, Inject>();
            default: return submit.template operator()<2, Inject>();
            }
        };
        if (r.inject != nullptr)
            columns.template operator()<true>();
        else
            columns.template operator()<false>();
    });
}

// a programmatic dependent of the down kernel, or (`plain`) a plain launch
void launch_stream_up(const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool plain) {
    const int m = r.in.columns;
    const bool stage = stream_stages(r, mode);
    const float* values = s.partials;
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    constexpr auto kernel = grouped_up_kernel<Sg, 16, true>;
    const int bytes = prepare_shared<S::kSharedBytes, kernel>();
    const dim3 grid(G::kTotal / S::kBlockRows);
    const UpOutput output{s.normalized, r.mixed, m};
    const float* staged = stage ? s.staged : nullptr;
    if (plain)
        kernel<<<grid, S::kThreads, bytes, stream>>>((const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                                     reinterpret_cast<const Bf*>(r.up.scales), output, values, staged,
                                                     r.in.R_out);
    else
        FP8_TMA_CUDA_CHECK(launch_dependent({grid, dim3(S::kThreads), std::size_t(bytes), stream}, kernel,
                                            (const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                            reinterpret_cast<const Bf*>(r.up.scales), output, values, staged, r.in.R_out));
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void launch_stream(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    launch_stream_down(r, mode, s, stream);
    launch_stream_up(r, mode, s, stream, false);
}

// `dependent`: down_small starts during the combine (its weight tiles load while the combine runs); otherwise it is a
// plain launch after it
template <class Sg, int T, int Stages, bool Inject>
void launch_encoded_segments(const Read& r, Scratch s, cudaStream_t stream, bool dependent) {
    const int m = r.in.columns;
    using D = SmallDownSchedule<Sg, T, Stages>;
    constexpr auto kernel = down_small<Sg, T, Stages>;
    const int bytes = prepare_shared<D::kSharedBytes, kernel, true>();
    const dim3 grid(G::kRank / D::kBlockRows * Sg::kSegmentPartitions, div_up(m, T));
#if BASALT_CUDA_CC >= 90
    const Fp8TmaDescriptors maps{fp8_tma_map(s.codes, m, G::kTotal, D::kBlockTokens, D::kBlockK),
                                 fp8_tma_map(r.down.codes, G::kRank, G::kTotal, D::kBlockRows, D::kBlockK)};
    if (dependent)
        FP8_TMA_CUDA_CHECK(launch_dependent({grid, dim3(D::kThreads), std::size_t(bytes), stream}, kernel, maps, s.partials, m));
    else
        kernel<<<grid, D::kThreads, bytes, stream>>>(maps, s.partials, m);
#else
    (void) dependent;
    kernel<<<grid, D::kThreads, bytes, stream>>>(s.codes, r.down.codes, s.partials, m);
#endif
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    // The reduction consumes only partials and controls: its output replaces down's codes.
    const int controls = down_control_elements<Sg>(m, Inject);
    FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kRank / Sg::kUpGroup, m), dim3(Sg::kUpGroup), 0, stream},
                                   finish_small_down<Sg, Inject, T>, (const float*) s.partials,
                                   reinterpret_cast<const Bf*>(r.down.scales), (const float*) s.controls, s.codes,
                                   s.controls + controls, r.inject_out, m));
}

void launch_encoded(const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool dependent_down) {
    const int m = r.in.columns;
    const bool inject = r.inject != nullptr;
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<bool Inject>() {
            with_segments(m, [&]<class Sg, int T, int Stages>() {
                // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
                launch_pdl(combine_stream_encode<Sg, M, Inject>, dim3(m * G::kStreams), dim3(256), 0, stream, r.in,
                           r.inject, s.codes, s.controls, s.normalized);
                FP8_TMA_CUDA_CHECK(cudaGetLastError());
                launch_encoded_segments<Sg, T, Stages, Inject>(r, s, stream, dependent_down);
            });
        };
        if (inject)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    });
    const int controls = with_segments(m, [&]<class Sg, int, int>() { return down_control_elements<Sg>(m, inject); });
    const std::uint8_t* ucodes = s.codes;
    const float* uscales = s.controls + controls;
    const UpOutput output{s.normalized, r.mixed, m};
    // the up product in tiles of 16 columns (or 4x16 weight-cached for m > 16), for every window width the same bits a column
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    if (m <= 80) {
        constexpr auto kernel = grouped_up_kernel<Sg, 16, false>;
        const int bytes = prepare_shared<S::kSharedBytes, kernel>();
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16)), dim3(S::kThreads),
                                             std::size_t(bytes), stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output,
                                            (const float*) nullptr, (const float*) nullptr, (float*) nullptr));
    } else if (m <= 160) {
        constexpr int kChunks = 2;
        constexpr auto kernel = grouped_up_wide_kernel<Sg, kChunks>;
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16 * kChunks)), dim3(S::kThreads),
                                             0, stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output));
    } else {
        constexpr int kChunks = 4;
        constexpr auto kernel = grouped_up_wide_kernel<Sg, kChunks>;
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16 * kChunks)), dim3(S::kThreads),
                                             0, stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output));
    }
}

// The read's copies and inputs (false: w_down or w_up has no copy); an invalid read aborts.
bool prepare_read(const HcFusedArgs& a, Read& r, Mode& mode) {
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto d = g_copies.find(a.w_down), u = g_copies.find(a.w_up);
        if (d == g_copies.end() || u == g_copies.end()) return false;
        r.down = d->second;
        r.up = u->second;
    }
    if ((a.tap_bf16 != nullptr && a.tap_ld < a.n_embd) ||
        a.T < 1 || a.T > kMaxColumns || a.n_embd != G::kWidth || (a.apply && a.inj_prev == nullptr) ||
        (a.c_parts != nullptr && (a.c_k < 1 || a.c_k > kMaxParts)) ||
        (a.w_inject != nullptr && a.inject_out == nullptr)) {
        basalt::log::error("basalt", "hc read: invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    r.in = Inputs{a.R, a.R_out, a.bo_prev, a.c_parts, a.c_w, a.c_shared, a.c_k, a.inj_prev, a.w_norm, a.eps, a.T};
    r.inject = reinterpret_cast<const Bf*>(a.w_inject);
    r.inject_out = a.w_inject != nullptr ? a.inject_out : nullptr;
    r.mixed = a.mixed;
    mode = !a.apply ? Mode::None : a.c_parts != nullptr ? Mode::Parts : Mode::Block;
    return true;
}

}  // namespace

bool hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    if (try_scratch_base(true) == nullptr) return false;
    std::lock_guard<std::mutex> lock(g_mu);
    g_copies[w] = Fp8Copy{codes, scales};
    return true;
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch();
    if (a.T <= kStreamColumns)
        launch_stream(r, mode, s, stream);
    else
        launch_encoded(r, mode, s, stream, true);
    if (a.tap_bf16 != nullptr) copy_2d_f32_to_bf16(a.tap_bf16, a.tap_ld, a.mixed, a.n_embd, a.T, stream);
    if (a.xq != nullptr) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

namespace hc_fp8_mix_internal {

bool read_on(const HcFusedArgs& a, Route route, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch();
    if (route == Route::Stream)
        launch_stream(r, mode, s, stream);
    else
        launch_encoded(r, mode, s, stream, route == Route::Encoded);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

bool stream_kernel(const HcFusedArgs& a, bool up, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch_at(0);
    if (up)
        launch_stream_up(r, mode, s, stream, true);
    else
        launch_stream_down(r, mode, s, stream);
    return true;
}

}  // namespace hc_fp8_mix_internal

std::uint64_t hc_fp8_mix_scratch_bytes() { return (std::uint64_t) (kSlots * kSlotBytes); }

}  // namespace basalt::kernels
#else
// sm_86 (Ampere): no FP8 tensor cores and no cvt.rn.f16x2.e4m3x2, so the read runs the BF16 chain this fork carried
// before the v0.8.0 rebase dropped it: the pack's E4M3 copies decode in software (cuda_fp8.h falls back to exact
// rounding below sm_89) and the combine runs on CUDA cores. The down and up products run on the FP16 tensor cores with
// FP32 sums: an E4M3 code is exact in FP16, and one read of the weights serves eight tokens.
namespace basalt::kernels {
namespace {
using Bf = __nv_bfloat16;

constexpr int kAdaWidth = 2048;
constexpr int kAdaStreams = 4;
constexpr int kAdaTotal = kAdaWidth * kAdaStreams;
constexpr int kAdaRank = 256;
constexpr int kAdaMaxColumns = 512;

enum class AdaMode { None, Block, Parts };

struct AdaInputs {
    const float* R;
    float* R_out;
    const float* bo;
    const float* c_parts;
    const float* c_w;
    const float* c_shared;
    int c_k;
    const float* inj_prev;
    const float* w_norm;
    float epsilon;
    int columns;
};

struct Fp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};

// The injection of a token sums over its four streams, a block each: the blocks leave their parts here. Zeroed when
// allocated; the counter goes up by four a launch.
struct AdaInject {
    float part[kAdaStreams][kAdaStreams];   // [stream][output]
    unsigned in;
};

struct AdaScratch {
    Bf* normalized;  // [kAdaMaxColumns][kAdaTotal]
    float* lo;       // [kAdaMaxColumns][kAdaRank]
    AdaInject* inject;   // [kAdaMaxColumns]
};

std::mutex g_mu;
std::unordered_map<const void*, Fp8Copy> g_copies;
std::unordered_map<int, AdaScratch> g_ada_scratch;

AdaScratch ada_scratch(bool allocate) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(g_mu);
    AdaScratch& s = g_ada_scratch[dev];
    if (s.normalized == nullptr && allocate) {
        const std::size_t norm_bytes = (std::size_t) kAdaMaxColumns * kAdaTotal * sizeof(Bf);
        const std::size_t lo_bytes = (std::size_t) kAdaMaxColumns * kAdaRank * sizeof(float);
        char* base = nullptr;
        if (cudaMalloc(&base, hc_fp8_mix_scratch_bytes()) == cudaSuccess) {
            s.inject = reinterpret_cast<AdaInject*>(base + norm_bytes + lo_bytes);
            FP8_TMA_CUDA_CHECK(cudaMemset(s.inject, 0, kAdaMaxColumns * sizeof(AdaInject)));
            FP8_TMA_CUDA_CHECK(cudaStreamSynchronize(nullptr));   // reads come on other streams
            s.normalized = reinterpret_cast<Bf*>(base);
            s.lo = reinterpret_cast<float*>(base + norm_bytes);
        } else {
            (void) cudaGetLastError();
        }
    }
    if (s.normalized == nullptr && !allocate) {
        basalt::log::error("basalt", "hc read: no VRAM for the reads' scratch on CUDA%d", dev);
        std::abort();
    }
    return s;
}

__device__ __forceinline__ float ada_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float ada_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float ada_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// A block a stream of a token. Each stream has its own norm, so no block waits for another; the last of a token's four adds
// up the injection.
template <AdaMode M, bool Inject>
__global__ void ada_combine_norm_inject_kernel(AdaInputs o, const Bf* w_inject, Bf* normalized, float* inject_out, AdaInject* inject) {
    const int s = blockIdx.x, t = blockIdx.y;
    const int d = threadIdx.x * 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const std::int64_t row = (std::int64_t) t * kAdaStreams + s;

    __shared__ float sums[kAdaStreams][8];
    __shared__ float inv;

    // Every load goes out ahead of the first store and the first wait: the time is the memory's latency.
    const auto load = [](const float* p, float (&v)[8]) {
        const float4 lo = *reinterpret_cast<const float4*>(p), hi = *reinterpret_cast<const float4*>(p + 4);
        v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
        v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    };
    float vals[8], gain[8], b[8]{}, gate = 0.0f;
    uint4 iw[kAdaStreams];
    load(o.R + row * kAdaWidth + d, vals);
    load(o.w_norm + s * kAdaWidth + d, gain);
    if constexpr (M != AdaMode::None) gate = o.inj_prev[row];
    if constexpr (Inject)
#pragma unroll
        for (int j = 0; j < kAdaStreams; ++j)
            iw[j] = *reinterpret_cast<const uint4*>(w_inject + (j * kAdaStreams + s) * kAdaWidth + d);
    if constexpr (M == AdaMode::Block) {
        load(o.bo + (std::int64_t) t * kAdaWidth + d, b);
    } else if constexpr (M == AdaMode::Parts) {
        for (int k = 0; k < o.c_k; ++k) {
            float part[8];
            load(o.c_parts + ((std::int64_t) t * o.c_k + k) * kAdaWidth + d, part);
            const float w = o.c_w[t * o.c_k + k];
#pragma unroll
            for (int i = 0; i < 8; ++i) b[i] = k == 0 ? part[i] * w : fmaf(part[i], w, b[i]);
        }
        if (o.c_shared != nullptr) {
            float part[8];
            load(o.c_shared + (std::int64_t) t * kAdaWidth + d, part);
#pragma unroll
            for (int i = 0; i < 8; ++i) b[i] += part[i];
        }
    }

    if constexpr (M != AdaMode::None) {
        gate = 2.0f * ada_sigmoid(gate * 0.25f);
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = fmaf(b[i], gate, vals[i]);
    }
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sq += vals[i] * vals[i];
    if (o.R_out != nullptr && (M != AdaMode::None || o.R_out != o.R)) {
        float* out = o.R_out + row * kAdaWidth + d;
        *reinterpret_cast<float4*>(out) = make_float4(vals[0], vals[1], vals[2], vals[3]);
        *reinterpret_cast<float4*>(out + 4) = make_float4(vals[4], vals[5], vals[6], vals[7]);
    }
    sq = ada_warp_sum(sq);
    if (lane == 0) sums[0][warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += sums[0][w];
        inv = rsqrtf(tot / (float) kAdaWidth + o.epsilon);
    }
    __syncthreads();

    __nv_bfloat162 np[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        np[p] = __floats2bfloat162_rn(vals[2 * p] * inv * gain[2 * p], vals[2 * p + 1] * inv * gain[2 * p + 1]);
    *reinterpret_cast<uint4*>(normalized + row * kAdaWidth + d) = *reinterpret_cast<const uint4*>(np);
    if constexpr (Inject) {
        float acc[kAdaStreams]{};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 x = __bfloat1622float2(np[p]);
#pragma unroll
            for (int j = 0; j < kAdaStreams; ++j) {
                const float2 w = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&iw[j])[p]);
                acc[j] = fmaf(x.y, w.y, fmaf(x.x, w.x, acc[j]));
            }
        }
#pragma unroll
        for (int j = 0; j < kAdaStreams; ++j) {
            const float v = ada_warp_sum(acc[j]);
            if (lane == 0) sums[j][warp] = v;
        }
        __syncthreads();
        if (warp != 0) return;
        AdaInject& e = inject[t];
        if (lane < kAdaStreams) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sums[lane][w];
            *(volatile float*) &e.part[s][lane] = sum;
        }
        __threadfence();
        __syncwarp();
        int last = 0;
        if (lane == 0) last = atomicAdd(&e.in, 1u) % kAdaStreams == kAdaStreams - 1;
        last = __shfl_sync(0xffffffffu, last, 0);
        __threadfence();
        if (last && lane < kAdaStreams) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < kAdaStreams; ++i) sum += *(volatile float*) &e.part[i][lane];
            inject_out[t * kAdaStreams + lane] = sum;
        }
    }
}

// D += A B: A 16 rows of 16, B 16 rows of 8 tokens, FP16 in, FP32 sums
__device__ __forceinline__ void ada_mma(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Word i of 16 E4M3 codes as two FP16 pairs of the codes' values / 256, exact, the subnormals too
__device__ __forceinline__ void ada_codes_f16(const uint4& w, int i, unsigned& lo, unsigned& hi) {
    const unsigned v = i == 0 ? w.x : i == 1 ? w.y : i == 2 ? w.z : w.w;
    const auto widen = [](unsigned u) {
        u = (u | (u << 8)) & 0x00ff00ffu;
        return ((u & 0x007f007fu) << 7) | ((u & 0x00800080u) << 8);
    };
    lo = widen(v & 0xffffu);
    hi = widen(v >> 16);
}
__device__ __forceinline__ unsigned ada_f16_pair(float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ unsigned ada_f16_pair(unsigned bf16x2) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf16x2));
    return ada_f16_pair(f.x, f.y);
}

// In both products a quad g of a warp holds the matrix rows g and g + 8 and the token g, and lane q of the quad the
// columns 16 q .. 16 q + 15 of every 64: what a lane loads is what its registers take, with no step between.
constexpr int kAdaTokens = 8;

// A block: 16 ranks by 8 tokens, each warp a sixteenth of the columns. Any number of tokens gives a token the same bits.
__global__ void ada_down_fp8_kernel(const Bf* normalized, const std::uint8_t* down_codes, const std::uint16_t* down_scales, float* lo,
                                    int columns) {
    constexpr int kWarps = 16, kSpan = kAdaTotal / kWarps, kAhead = 4;
    static_assert(kSpan % (64 * kAhead) == 0 && kAdaRank % 16 == 0);
    __shared__ float part[kWarps][4][32];
    const int t0 = blockIdx.y * kAdaTokens, r0 = blockIdx.x * 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const bool live = t0 + g < columns;
    const std::uint8_t* w = down_codes + (std::int64_t) (r0 + g) * kAdaTotal + warp * kSpan + q * 16;
    const Bf* x = normalized + (std::int64_t) (t0 + g) * kAdaTotal + warp * kSpan + q * 16;
    float acc[4]{};
    for (int d0 = 0; d0 < kSpan; d0 += 64 * kAhead) {
        uint4 wa[kAhead], wb[kAhead], xs[kAhead][2]{};
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const int d = d0 + 64 * i;
            wa[i] = *reinterpret_cast<const uint4*>(w + d);
            wb[i] = *reinterpret_cast<const uint4*>(w + 8 * kAdaTotal + d);
            if (live) {
                xs[i][0] = *reinterpret_cast<const uint4*>(x + d);
                xs[i][1] = *reinterpret_cast<const uint4*>(x + d + 8);
            }
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned a[4];
                ada_codes_f16(wa[i], k, a[0], a[2]);
                ada_codes_f16(wb[i], k, a[1], a[3]);
                const uint4& v = xs[i][k >> 1];
                ada_mma(acc, a, ada_f16_pair(k & 1 ? v.z : v.x), ada_f16_pair(k & 1 ? v.w : v.y));
            }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) part[warp][i][lane] = acc[i];
    __syncthreads();
    if (warp >= 4) return;
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < kWarps; ++p) sum += part[p][warp][lane];
    const int t = t0 + 2 * q + (warp & 1), r = r0 + g + (warp >> 1) * 8;
    if (t < columns) lo[t * kAdaRank + r] = ada_silu(sum * __bfloat162float(*reinterpret_cast<const Bf*>(down_scales + r)) * 64.0f);
}

// A warp: four features by 8 tokens, its 16 rows the features in each of the four streams.
constexpr int kAdaUpWarps = 2;
__global__ void ada_up_mix_fp8_kernel(const Bf* normalized, const float* lo, const std::uint8_t* up_codes, const std::uint16_t* up_scales,
                                      float* mixed, int columns) {
    static_assert(kAdaRank == 256 && kAdaStreams == 4);
    const int t0 = blockIdx.y * kAdaTokens, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int j = (blockIdx.x * kAdaUpWarps + (threadIdx.x >> 5)) * 4 + (g & 3);
    const int row[2] = {(g >> 2) * kAdaWidth + j, ((g >> 2) + 2) * kAdaWidth + j}, t[2] = {t0 + 2 * q, t0 + 2 * q + 1};
    const bool live = t0 + g < columns;
    uint4 w[2][4];
    float4 x[4][4]{};
    Bf scale[2], norm[2][2]{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) w[h][i] = reinterpret_cast<const uint4*>(up_codes + (std::int64_t) row[h] * kAdaRank)[4 * i + q];
        if (live)
#pragma unroll
            for (int k = 0; k < 4; ++k) x[i][k] = reinterpret_cast<const float4*>(lo + (t0 + g) * kAdaRank)[4 * (4 * i + q) + k];
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        scale[h] = *reinterpret_cast<const Bf*>(up_scales + row[h]);
#pragma unroll
        for (int c = 0; c < 2; ++c)
            if (t[c] < columns) norm[h][c] = normalized[(std::int64_t) t[c] * kAdaTotal + row[h]];
    }

    float acc[4]{};
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned a[4];
            ada_codes_f16(w[0][i], k, a[0], a[2]);
            ada_codes_f16(w[1][i], k, a[1], a[3]);
            ada_mma(acc, a, ada_f16_pair(x[i][k].x, x[i][k].y), ada_f16_pair(x[i][k].z, x[i][k].w));
        }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        float sum = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h)
            sum += ada_sigmoid(acc[2 * h + c] * 256.0f * __bfloat162float(scale[h])) * __bfloat162float(norm[h][c]);
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);   // streams 0 and 2 with 1 and 3
        if (g < 4 && t[c] < columns) mixed[(std::int64_t) t[c] * kAdaWidth + j] = sum * 0.25f;
    }
}

__global__ void ada_tap_bf16_kernel(const float* __restrict__ src, std::uint16_t* __restrict__ dst,
                                    int width, std::int64_t ld) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d < width)
        dst[(std::int64_t) t * ld + d] = __bfloat16_as_ushort(__float2bfloat16_rn(src[(std::int64_t) t * width + d]));
}
}  // namespace

std::uint64_t hc_fp8_mix_scratch_bytes() {
    return (std::size_t) kAdaMaxColumns * kAdaTotal * sizeof(Bf) +
           (std::size_t) kAdaMaxColumns * kAdaRank * sizeof(float) + kAdaMaxColumns * sizeof(AdaInject);
}

bool hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    if (ada_scratch(true).normalized == nullptr) return false;
    std::lock_guard<std::mutex> lock(g_mu);
    g_copies[w] = Fp8Copy{codes, scales};
    return true;
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    Fp8Copy down{}, up{};
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto d = g_copies.find(a.w_down), u = g_copies.find(a.w_up);
        if (d == g_copies.end() || u == g_copies.end()) return false;
        down = d->second;
        up = u->second;
    }
    if (a.T < 1 || a.T > kAdaMaxColumns || a.n_embd != kAdaWidth || (a.apply && a.inj_prev == nullptr) ||
        (a.w_inject != nullptr && a.inject_out == nullptr)) {
        basalt::log::error("basalt", "hc read: invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    const cudaStream_t stream = (cudaStream_t) stream_;
    const AdaScratch s = ada_scratch(false);
    const AdaInputs in{a.R, a.R_out, a.bo_prev, a.c_parts, a.c_w, a.c_shared, a.c_k, a.inj_prev, a.w_norm, a.eps, a.T};
    const Bf* w_inj = reinterpret_cast<const Bf*>(a.w_inject);
    const AdaMode mode = !a.apply ? AdaMode::None : a.c_parts != nullptr ? AdaMode::Parts : AdaMode::Block;
    const auto launch_combine = [&]<AdaMode M>() {
        const dim3 grid(kAdaStreams, a.T);
        if (w_inj != nullptr)
            ada_combine_norm_inject_kernel<M, true><<<grid, 256, 0, stream>>>(in, w_inj, s.normalized, a.inject_out, s.inject);
        else
            ada_combine_norm_inject_kernel<M, false><<<grid, 256, 0, stream>>>(in, nullptr, s.normalized, nullptr, nullptr);
    };
    switch (mode) {
    case AdaMode::None: launch_combine.template operator()<AdaMode::None>(); break;
    case AdaMode::Block: launch_combine.template operator()<AdaMode::Block>(); break;
    case AdaMode::Parts: launch_combine.template operator()<AdaMode::Parts>(); break;
    }
    const int tiles = (a.T + kAdaTokens - 1) / kAdaTokens;
    ada_down_fp8_kernel<<<dim3(kAdaRank / 16, tiles), 512, 0, stream>>>(s.normalized, down.codes, down.scales, s.lo, a.T);
    ada_up_mix_fp8_kernel<<<dim3(kAdaWidth / 4 / kAdaUpWarps, tiles), 32 * kAdaUpWarps, 0, stream>>>(s.normalized, s.lo, up.codes, up.scales,
                                                                                               a.mixed, a.T);
    if (a.xq != nullptr) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    if (a.tap_bf16 != nullptr) {
        const std::int64_t ld = a.tap_ld > 0 ? a.tap_ld : a.n_embd;
        ada_tap_bf16_kernel<<<dim3((a.n_embd + 255) / 256, a.T), 256, 0, stream>>>(a.mixed, a.tap_bf16, a.n_embd, ld);
    }
    return cudaGetLastError() == cudaSuccess;
}

namespace hc_fp8_mix_internal {

// The BF16 chain has no routes past the dispatch and no separate stream kernels: the tests that force one skip on
// builds below sm_89.
bool read_on(const HcFusedArgs& a, Route route, void* stream_) {
    (void) a; (void) route; (void) stream_;
    return false;
}

bool stream_kernel(const HcFusedArgs& a, bool up, void* stream_) {
    (void) a; (void) up; (void) stream_;
    return false;
}

}  // namespace hc_fp8_mix_internal

}  // namespace basalt::kernels
#endif  // BASALT_CUDA_CC >= 89
