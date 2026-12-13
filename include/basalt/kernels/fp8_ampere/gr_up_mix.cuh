// include/basalt/kernels/fp8_ampere/gr_up_mix.cuh - the sm_86 (Ampere) hyper-connection up product and mix.
//
// sm_86 has no FP8 tensor cores and no hardware E4M3->float conversion (the F2FP family is sm_89+), so the
// plain path converts every code in software, ~14 instructions each, and it did that once per element per
// (token, row) pair: one token per block meant the weight was read, and converted, again for every token.
// This kernel stages the weight tile once per block and reuses it across the block's tokens, so each weight
// element is converted once per block instead of once per token.
//
// The arithmetic is the one gr_up_mix_f8_ampere_kernel computes, unchanged:
//
//     for each stream c:  g_c = (lq[t] . wq[c*N + d]) * ls[t] * ws[c*N + d]
//                         x_c = R[t*D + c*N + d] * rs[t*HC + c] * w_norm[c*N + d]
//     out[t][d] = ( sum_c x_c * sigm(g_c) ) / HC
//
// The accumulator is per (token, column, stream) and lives in a register for the whole k loop, so a token's
// output does not depend on how many tokens the call carried or on the token's position in the call.
//
// The GEMV kernel below is the one this replaces.  It stays here as the parity reference the test compares
// against; production never instantiates it.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::fp8_ampere {

// ---- the tile -------------------------------------------------------------------------------------------------
// A block covers kMixTokens tokens and kMixCols columns d, all HC streams.  The weight tile is HC * kMixCols
// rows of LR bytes; the activation tile is kMixTokens rows of LR bytes.  Both are staged one k-chunk at a
// time, in BF16.
constexpr int kMixTokens = 64;   // tokens a block covers
constexpr int kMixCols = 32;     // columns d a block covers
constexpr int kMixK = 64;        // bytes of k a stage covers
constexpr int kMixThreads = 256;
// The shared row pitch, in bf16 elements, must be a multiple of 8 so a 16-byte store lands aligned
// (kMixPitch * 2 = 144 bytes, a multiple of 16).
constexpr int kMixPitch = kMixK + 8;
// A warp takes the block's 32 columns; the 8 warps split the block's tokens.
constexpr int kMixTokPerThread = kMixTokens / (kMixThreads / 32);

// 16 E4M3 codes -> 16 BF16, packed low half first.  __bfloat16_as_ushort is the bit-preserving conversion:
// assigning __float2bfloat16 to a uint16_t converts by value and yields denormals.
__device__ __forceinline__ void cvt16_e4m3_to_bf16(const uint4& v, uint4& o0, uint4& o1) {
    const std::uint8_t* b = reinterpret_cast<const std::uint8_t*>(&v);
    uint16_t t[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        t[i] = __bfloat16_as_ushort(__float2bfloat16(float(*reinterpret_cast<const __nv_fp8_e4m3*>(&b[i]))));
    o0 = make_uint4(*reinterpret_cast<const uint32_t*>(&t[0]), *reinterpret_cast<const uint32_t*>(&t[2]),
                    *reinterpret_cast<const uint32_t*>(&t[4]), *reinterpret_cast<const uint32_t*>(&t[6]));
    o1 = make_uint4(*reinterpret_cast<const uint32_t*>(&t[8]), *reinterpret_cast<const uint32_t*>(&t[10]),
                    *reinterpret_cast<const uint32_t*>(&t[12]), *reinterpret_cast<const uint32_t*>(&t[14]));
}

// The output images: the BF16 and the FP16 rows of the mix, the same rounding the model's own path uses.
__device__ __forceinline__ uint16_t mix_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ uint16_t mix_fp16(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

// ---- the tiled product and mix --------------------------------------------------------------------------------
// N, HC, LR and D are the model's shape; the kernel is instantiated once per shape (the .inc includes this
// header inside the shape's namespace).
template <int N, int HC, int LR, int D>
__global__ __launch_bounds__(kMixThreads) void gr_up_mix_f8_ampere_tiled_kernel(
    const uint8_t* __restrict__ lq, const float* __restrict__ ls, const uint8_t* __restrict__ wq,
    const uint16_t* __restrict__ ws, const uint16_t* __restrict__ R, const float* __restrict__ rs,
    const float* __restrict__ w_norm, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
    uint16_t* __restrict__ mixed_h, int64_t T) {
    // The shared tiles: the weight rows of the block's columns (HC * kMixCols rows) and the activations of
    // the block's tokens (kMixTokens rows), both in BF16, staged one k-chunk at a time.
    __shared__ __align__(16) __nv_bfloat16 Xs[kMixTokens][kMixPitch];    // [token][k]
    __shared__ __align__(16) __nv_bfloat16 Ws[HC * kMixCols][kMixPitch]; // [c * kMixCols + col][k]

    const int tid = threadIdx.x;
    const int64_t t0 = (int64_t) blockIdx.y * kMixTokens;
    const int d0 = (int) blockIdx.x * kMixCols;
    const int col = tid & 31;          // the thread's column d
    const int tgroup = tid >> 5;       // the thread's token group

    // The gate accumulator per (stream, token of the thread).
    float acc[HC][kMixTokPerThread];
#pragma unroll
    for (int c = 0; c < HC; ++c)
#pragma unroll
        for (int q = 0; q < kMixTokPerThread; ++q) acc[c][q] = 0.0f;

    for (int k0 = 0; k0 < LR; k0 += kMixK) {
        __syncthreads();   // the previous stage's readers are done with the shared tiles
        // stage the activations: kMixTokens rows of kMixK bytes, converted once
        {
            const int row = tid >> 2, ch = tid & 3;
            const int64_t t = t0 + row;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (t < T) v = *reinterpret_cast<const uint4*>(lq + t * LR + k0 + ch * 16);
            uint4 o0, o1;
            cvt16_e4m3_to_bf16(v, o0, o1);
            *reinterpret_cast<uint4*>(&Xs[row][ch * 16]) = o0;
            *reinterpret_cast<uint4*>(&Xs[row][ch * 16 + 8]) = o1;
        }
        // stage the weights: HC * kMixCols rows of kMixK bytes, converted once
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * kMixThreads;
            const int row = id >> 2, ch = id & 3;
            const int c = row / kMixCols, cl = row % kMixCols;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (d0 + cl < N)
                v = *reinterpret_cast<const uint4*>(wq + ((int64_t) c * N + d0 + cl) * LR + k0 + ch * 16);
            uint4 o0, o1;
            cvt16_e4m3_to_bf16(v, o0, o1);
            *reinterpret_cast<uint4*>(&Ws[row][ch * 16]) = o0;
            *reinterpret_cast<uint4*>(&Ws[row][ch * 16 + 8]) = o1;
        }
        __syncthreads();   // the tiles are complete before anyone reads them

        // The product: the thread's column d and its tokens, over the stage's k values.  Each k value is a
        // separate product: the sum of the products, not the product of the sums.
#pragma unroll
        for (int kk = 0; kk < kMixK; kk += 4) {
            float x[kMixTokPerThread][4];
#pragma unroll
            for (int q = 0; q < kMixTokPerThread; ++q) {
                const uint2 raw = *reinterpret_cast<const uint2*>(&Xs[tgroup * kMixTokPerThread + q][kk]);
                const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 x0 = __bfloat1622float2(h[0]);
                const float2 x1 = __bfloat1622float2(h[1]);
                x[q][0] = x0.x; x[q][1] = x0.y; x[q][2] = x1.x; x[q][3] = x1.y;
            }
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const uint2 raw = *reinterpret_cast<const uint2*>(&Ws[c * kMixCols + col][kk]);
                const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 w0 = __bfloat1622float2(h[0]);
                const float2 w1 = __bfloat1622float2(h[1]);
                const float w[4] = {w0.x, w0.y, w1.x, w1.y};
#pragma unroll
                for (int q = 0; q < kMixTokPerThread; ++q)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[c][q] = fmaf(x[q][e], w[e], acc[c][q]);
            }
        }
    }

    // The mix: the gate's sigmoid, the residual rows and the per-stream scales.
    const int d = d0 + col;
    if (d >= N) return;
#pragma unroll
    for (int q = 0; q < kMixTokPerThread; ++q) {
        const int64_t t = t0 + tgroup * kMixTokPerThread + q;
        if (t >= T) continue;
        const float sa = ls[t];
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int64_t row = (int64_t) c * N + d;
            const float sw = __uint_as_float((uint32_t) ws[row] << 16);
            const float g = acc[c][q] * sa * sw;
            const float rv = __uint_as_float((uint32_t) R[t * D + row] << 16);
            const float x = rv * rs[t * HC + c] * w_norm[row];
            s = fmaf(x, sigm(g), s);
        }
        s /= (float) HC;
        const int64_t idx = t * N + d;
        if (mixed) mixed[idx] = s;
        if (mixed16) mixed16[idx] = mix_bf16(s);
        if (mixed_h) mixed_h[idx] = mix_fp16(s);
    }
}

// ---- the GEMV product this replaces (the parity reference) ---------------------------------------------------
template <int N, int HC, int LR, int D>
__global__ void gr_up_mix_f8_ampere_gemv_kernel(const uint8_t* __restrict__ lq, const float* __restrict__ ls,
                                                 const uint8_t* __restrict__ wq, const uint16_t* __restrict__ ws,
                                                 const uint16_t* __restrict__ R, const float* __restrict__ rs,
                                                 const float* __restrict__ w_norm, float* __restrict__ mixed,
                                                 uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h,
                                                 int64_t T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = (int) blockIdx.x * 4 + warp;
    const int64_t t = (int64_t) blockIdx.y;
    if (t >= T || d >= N) return;

    const uint4* xv = reinterpret_cast<const uint4*>(lq + t * LR);
    constexpr int K16 = LR >> 4;
    const float sa = ls[t];
    float s = 0.0f;

#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t row = (int64_t) c * N + d;
        const uint4* wv = reinterpret_cast<const uint4*>(wq + row * LR);
        float acc = 0.0f;
        for (int i = lane; i < K16; i += 32) {
            const uint4 a = xv[i];
            const uint4 b = wv[i];
            const uint8_t* ab = reinterpret_cast<const uint8_t*>(&a);
            const uint8_t* bb = reinterpret_cast<const uint8_t*>(&b);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float fa = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&ab[j]));
                const float fb = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&bb[j]));
                acc = fmaf(fa, fb, acc);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);

        if (lane == 0) {
            const float sw = __uint_as_float((uint32_t) ws[row] << 16);
            const float g = acc * sa * sw;
            const float rv = __uint_as_float((uint32_t) R[t * D + row] << 16);
            const float x = rv * rs[t * HC + c] * w_norm[row];
            s = fmaf(x, sigm(g), s);
        }
    }

    if (lane == 0) {
        s /= (float) HC;
        const int64_t idx = t * N + d;
        if (mixed) mixed[idx] = s;
        if (mixed16) mixed16[idx] = mix_bf16(s);
        if (mixed_h) mixed_h[idx] = mix_fp16(s);
    }
}

// ---- launchers ------------------------------------------------------------------------------------------------
template <int N, int HC, int LR, int D>
void launch_gr_up_mix_f8_ampere_tiled(const uint8_t* lq, const float* ls, const uint8_t* wq, const uint16_t* ws,
                                       const uint16_t* R, const float* rs, const float* w_norm, float* mixed,
                                       uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    if (T <= 0) return;
    const dim3 grid((N + kMixCols - 1) / kMixCols, (unsigned) ((T + kMixTokens - 1) / kMixTokens));
    gr_up_mix_f8_ampere_tiled_kernel<N, HC, LR, D>
        <<<grid, kMixThreads, 0, (cudaStream_t) stream>>>(lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T);
}

// The GEMV schedule this replaces: one token per block, four columns per block.
template <int N, int HC, int LR, int D>
void launch_gr_up_mix_f8_ampere_gemv(const uint8_t* lq, const float* ls, const uint8_t* wq, const uint16_t* ws,
                                     const uint16_t* R, const float* rs, const float* w_norm, float* mixed,
                                     uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    if (T <= 0) return;
    const dim3 grid((N + 3) / 4, (unsigned) T);
    gr_up_mix_f8_ampere_gemv_kernel<N, HC, LR, D>
        <<<grid, 128, 0, (cudaStream_t) stream>>>(lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T);
}

}  // namespace basalt::kernels::fp8_ampere
