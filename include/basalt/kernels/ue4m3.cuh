#pragma once

#include <cstdint>

namespace basalt::kernels {

// NVFP4's block scale in both halves of an f16 pair. Ignore the sign bit and map the reserved NaN to zero.
__device__ __forceinline__ uint32_t ue4m3_f16x2(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t d;
    asm("{ .reg .b32 r, z; .reg .b16 t; prmt.b32 r, %1, 0, 0x4400; cvt.u16.u32 t, r; cvt.rn.f16x2.e4m3x2 %0, t;"
        " and.b32 %0, %0, 0x7FFF7FFF; mov.b32 z, 0; max.f16x2 %0, %0, z; }" : "=r"(d) : "r"(x));
    return d;
#else
    const uint32_t a = x & 0x7Fu;
    uint32_t h = 0u;
    if (a != 0u && a != 0x7Fu) {
        const uint32_t e = a >> 3;
        const uint32_t m = a & 7u;
        if (e == 0u) {
            const uint32_t p = 31u - __clz(m);
            h = ((6u + p) << 10) | (((m << (3u - p)) & 7u) << 7);
        } else {
            h = ((e + 8u) << 10) | (m << 7);
        }
    }
    return h | (h << 16);
#endif
}

}  // namespace basalt::kernels
