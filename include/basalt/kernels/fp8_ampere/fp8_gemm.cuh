// include/basalt/kernels/fp8_ampere/fp8_gemm.cuh - the sm_86 (Ampere) row-scaled E4M3 W8A8 product.
//
// sm_86 has no FP8 tensor cores and no hardware E4M3->float conversion (the F2FP family is sm_89+), so the
// plain path converts every code in software, ~14 instructions each.  The fallback this replaces paid that
// conversion once per element per (token, row) pair, because it computed one token per block: the weight was
// read, and converted, again for every token.  That is the whole cost of the kernel, not the memory traffic.
//
// The tiled kernel here stages the weight tile once per block and reuses it across the block's tokens, so each
// weight element is converted once per block instead of once per token, and the activation tile once per block
// instead of once per row.  A block covers kTileTokens tokens by kTileRows output rows, marching k in
// kTileK-byte stages.  The accumulator is per (token, row) and lives in a register for the whole k loop, so a
// token's output does not depend on how many tokens the call carried or on the token's position in the call.
//
// The GEMV kernel below is the one this replaces.  It stays here as the parity reference the test compares
// against; production never instantiates it.
//
// Operands (as in basalt/kernels/fp8_gemm.hpp): activation codes x [tokens][k] E4M3 with one FP32 scale per
// token, weight codes w [rows][k] E4M3 with one BF16 scale per row; out[token][row] = (x[token] . w[row]) *
// x_scale[token] * w_scale[row].
#pragma once

#include "basalt/kernels/fp8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::fp8_ampere {

// ---- the tile -------------------------------------------------------------------------------------------------
constexpr int kTileTokens = 128;   // tokens a block covers
constexpr int kTileRows = 64;      // output rows a block covers
constexpr int kTileK = 64;         // bytes of k a stage covers
constexpr int kTileThreads = 256;
// The shared row pitch, in bf16 elements, must be a multiple of 8 so that a 16-byte store lands aligned.
constexpr int kPitch = kTileK + 8;
// Per thread: kTileTokens/kPerTokenGroups tokens by kTileRows/kPerRowGroups rows.
constexpr int kPerTokenGroups = kTileThreads / 16;   // 16 thread groups over the tokens
constexpr int kPerRowGroups = kTileThreads / 16;     // 16 thread groups over the rows
constexpr int kTokensPerThread = kTileTokens / kPerTokenGroups;   // 8
constexpr int kRowsPerThread = kTileRows / kPerRowGroups;         // 4

// 16 E4M3 codes -> 16 BF16, packed low half first (bf16 element i of a pair lives in bits 16*(i&1) of the
// register).  __bfloat16_as_ushort is the bit-preserving conversion: assigning __float2bfloat16 to a uint16_t
// converts by value and yields denormals.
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

// 4 BF16 -> 4 float.
__device__ __forceinline__ void ld4_bf16(const __nv_bfloat16* p, float* f) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 a = __bfloat1622float2(h[0]);
    const float2 b = __bfloat1622float2(h[1]);
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
}

// ---- the tiled product ----------------------------------------------------------------------------------------
// Mode: 0 BF16 out, 1 FP32 out, 2 the SwiGLU gate|up product (the up rows follow the gate rows), 3 the shared
// expert's down product (routed + beta * product).
template <int Mode>
__global__ __launch_bounds__(kTileThreads) void fp8_a8_gemm_ampere_tiled_kernel(Fp8A8Gemm g, void* out,
                                                                                 const float* beta,
                                                                                 const float* routed) {
    constexpr int kRowsPerOut = (Mode == 2) ? 2 : 1;
    const int out_rows = (Mode == 2) ? (g.rows >> 1) : g.rows;

    __shared__ __nv_bfloat16 As[kTileTokens][kPitch];              // [token][k]
    __shared__ __nv_bfloat16 Bs[kRowsPerOut][kTileRows][kPitch];   // [sub][row][k]

    const int tid = threadIdx.x;
    const int t0 = blockIdx.y * kTileTokens;
    const int r0 = blockIdx.x * kTileRows;

    float acc[kRowsPerOut][kTokensPerThread][kRowsPerThread];
#pragma unroll
    for (int sub = 0; sub < kRowsPerOut; ++sub)
#pragma unroll
        for (int q = 0; q < kTokensPerThread; ++q)
#pragma unroll
            for (int p = 0; p < kRowsPerThread; ++p) acc[sub][q][p] = 0.0f;

    for (int k0 = 0; k0 < g.k; k0 += kTileK) {
        __syncthreads();   // the previous stage's readers are done with the shared tiles
        // stage A: the activations of the block's tokens, converted once
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * kTileThreads;
            const int tl = id >> 2, ch = id & 3;
            const int64_t t = (int64_t) t0 + tl;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (t < g.tokens) v = *reinterpret_cast<const uint4*>(g.x + t * g.k + k0 + ch * 16);
            uint4 o0, o1;
            cvt16_e4m3_to_bf16(v, o0, o1);
            *reinterpret_cast<uint4*>(&As[tl][ch * 16]) = o0;
            *reinterpret_cast<uint4*>(&As[tl][ch * 16 + 8]) = o1;
        }
        // stage B: the weight rows of the block's output rows, converted once
#pragma unroll
        for (int sub = 0; sub < kRowsPerOut; ++sub) {
#pragma unroll
            for (int i = 0; i < (kRowsPerOut == 1 ? 1 : 1); ++i) {
                const int id = tid + i * kTileThreads;
                const int rl = id >> 2, ch = id & 3;
                const int64_t r = (int64_t) r0 + rl;
                uint4 v = make_uint4(0, 0, 0, 0);
                // the SwiGLU mode's up rows follow the gate rows, past the block's output rows
                if (r < out_rows) {
                    const int64_t row = (Mode == 2 && sub == 1) ? r + out_rows : r;
                    v = *reinterpret_cast<const uint4*>(g.w + row * g.k + k0 + ch * 16);
                }
                uint4 o0, o1;
                cvt16_e4m3_to_bf16(v, o0, o1);
                *reinterpret_cast<uint4*>(&Bs[sub][rl][ch * 16]) = o0;
                *reinterpret_cast<uint4*>(&Bs[sub][rl][ch * 16 + 8]) = o1;
            }
        }
        __syncthreads();   // the tiles are complete before anyone reads them

        const int tb = tid >> 4;   // the thread's token group
        const int rb = tid & 15;   // the thread's row group
#pragma unroll
        for (int kk = 0; kk < kTileK; kk += 4) {
            float a[kTokensPerThread][4];
            float b[kRowsPerOut][kRowsPerThread][4];
#pragma unroll
            for (int q = 0; q < kTokensPerThread; ++q) ld4_bf16(&As[tb + q * 16][kk], a[q]);
#pragma unroll
            for (int sub = 0; sub < kRowsPerOut; ++sub)
#pragma unroll
                for (int q = 0; q < kRowsPerThread; ++q) ld4_bf16(&Bs[sub][rb + q * 16][kk], b[sub][q]);
#pragma unroll
            for (int sub = 0; sub < kRowsPerOut; ++sub)
#pragma unroll
                for (int q = 0; q < kTokensPerThread; ++q)
#pragma unroll
                    for (int p = 0; p < kRowsPerThread; ++p)
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[sub][q][p] = fmaf(a[q][e], b[sub][p][e], acc[sub][q][p]);
        }
    }

#pragma unroll
    for (int q = 0; q < kTokensPerThread; ++q) {
        const int64_t t = (int64_t) t0 + (tid >> 4) + q * 16;
        if (t >= g.tokens) continue;
        const float xs = g.x_scales[t];
#pragma unroll
        for (int p = 0; p < kRowsPerThread; ++p) {
            const int64_t r = (int64_t) r0 + (tid & 15) + p * 16;
            if (r >= out_rows) continue;
            if constexpr (Mode == 2) {
                const float wg = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&g.w_scales[r]));
                const float wu = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&g.w_scales[r + out_rows]));
                const float gv = acc[0][q][p] * xs * wg;
                const float uv = acc[1][q][p] * xs * wu;
                const float silu = gv / (1.0f + expf(-gv));
                reinterpret_cast<__nv_bfloat16*>(out)[(std::size_t) t * out_rows + r] = __float2bfloat16(silu * uv);
            } else {
                const float ws = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&g.w_scales[r]));
                const float val = acc[0][q][p] * xs * ws;
                const std::size_t idx = (std::size_t) t * g.rows + r;
                if constexpr (Mode == 0) {
                    reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16(val);
                } else if constexpr (Mode == 1) {
                    reinterpret_cast<float*>(out)[idx] = val;
                } else if constexpr (Mode == 3) {
                    const float base = routed ? routed[idx] : 0.0f;
                    reinterpret_cast<float*>(out)[idx] = base + beta[t] * val;
                }
            }
        }
    }
}

// ---- the GEMV product this replaces (the parity reference) ---------------------------------------------------
__device__ __forceinline__ float dot_e4m3_vec(const std::uint8_t* __restrict__ xp, const std::uint8_t* __restrict__ wp,
                                              int k, int lane) {
    float acc = 0.0f;
    const int k16 = k >> 4;
    const uint4* xv = reinterpret_cast<const uint4*>(xp);
    const uint4* wv = reinterpret_cast<const uint4*>(wp);
    for (int i = lane; i < k16; i += 32) {
        const uint4 a = xv[i];
        const uint4 b = wv[i];
        const std::uint8_t* ab = reinterpret_cast<const std::uint8_t*>(&a);
        const std::uint8_t* bb = reinterpret_cast<const std::uint8_t*>(&b);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float fa = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&ab[j]));
            const float fb = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&bb[j]));
            acc = fmaf(fa, fb, acc);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, offset);
    return acc;
}

template <int Mode>
__global__ void fp8_a8_gemm_ampere_gemv_kernel(Fp8A8Gemm g, void* out, const float* beta, const float* routed) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int tok = blockIdx.y;
    const int out_rows = (Mode == 2) ? (g.rows >> 1) : g.rows;
    if (tok >= g.tokens || row >= out_rows) return;

    const std::uint8_t* xp = g.x + (std::size_t) tok * g.k;
    const float xs = g.x_scales[tok];

    if constexpr (Mode == 2) {
        const int r_up = row + out_rows;
        const float dot_g = dot_e4m3_vec(xp, g.w + (std::size_t) row * g.k, g.k, lane);
        const float dot_u = dot_e4m3_vec(xp, g.w + (std::size_t) r_up * g.k, g.k, lane);
        if (lane == 0) {
            const float wg = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&g.w_scales[row]));
            const float wu = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&g.w_scales[r_up]));
            const float gv = dot_g * xs * wg;
            const float uv = dot_u * xs * wu;
            const float silu = gv / (1.0f + expf(-gv));
            reinterpret_cast<__nv_bfloat16*>(out)[(std::size_t) tok * out_rows + row] = __float2bfloat16(silu * uv);
        }
    } else {
        const float dot = dot_e4m3_vec(xp, g.w + (std::size_t) row * g.k, g.k, lane);
        if (lane == 0) {
            const float ws = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&g.w_scales[row]));
            const float val = dot * xs * ws;
            const std::size_t idx = (std::size_t) tok * g.rows + row;
            if constexpr (Mode == 0) {
                reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16(val);
            } else if constexpr (Mode == 1) {
                reinterpret_cast<float*>(out)[idx] = val;
            } else if constexpr (Mode == 3) {
                const float base = routed ? routed[idx] : 0.0f;
                reinterpret_cast<float*>(out)[idx] = base + beta[tok] * val;
            }
        }
    }
}

// ---- launchers ------------------------------------------------------------------------------------------------
// The tiled schedule: a block covers kTileTokens tokens by kTileRows output rows.
template <int Mode>
void launch_ampere_fp8_gemm_tiled(const Fp8A8Gemm& g, void* out, void* stream, const float* beta = nullptr,
                                  const float* routed = nullptr) {
    if (g.tokens <= 0 || g.rows <= 0) return;
    const int out_rows = (Mode == 2) ? (g.rows >> 1) : g.rows;
    const dim3 grid((out_rows + kTileRows - 1) / kTileRows, (g.tokens + kTileTokens - 1) / kTileTokens);
    fp8_a8_gemm_ampere_tiled_kernel<Mode>
        <<<grid, kTileThreads, 0, (cudaStream_t) stream>>>(g, out, beta, routed);
}

// The GEMV schedule this replaces: one token per block, four rows per block.
template <int Mode>
void launch_ampere_fp8_gemm_gemv(const Fp8A8Gemm& g, void* out, void* stream, const float* beta = nullptr,
                                 const float* routed = nullptr) {
    if (g.tokens <= 0 || g.rows <= 0) return;
    const int out_rows = (Mode == 2) ? (g.rows >> 1) : g.rows;
    const dim3 grid((out_rows + 3) / 4, g.tokens);
    fp8_a8_gemm_ampere_gemv_kernel<Mode><<<grid, 128, 0, (cudaStream_t) stream>>>(g, out, beta, routed);
}

}  // namespace basalt::kernels::fp8_ampere
