// src/kernels/cpu/mxfp4_avx512_base.cpp - mxfp4_avx512.cpp built for AVX-512 F/BW/VL/DQ without VNNI or VBMI: the four-wise
// sums by `vpmaddubsw` + `vpmaddwd`, exact at these magnitudes, so the results equal the VNNI build's bit for bit. Called
// behind cpu_avx512_base_ok().

#define BASALT_FP4_512_VNNI 0
#define BASALT_FP4_512_EXPORT(name) name##_base
#include "mxfp4_avx512.cpp"
