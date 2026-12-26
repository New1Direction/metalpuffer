// Register-blocked product with every trip count known at compile time and no packing.
// Eight rows by two vectors, twice the accumulators that a latency of four cycles on two units
// needs, so that each row of B is loaded half as often.
//
// Differs from gemm-wide-vectors in the number of rows per block. Clang splits 512-bit vectors into 256-bit halves
// on x86 unless a function asks for more, which doubles the accumulators and wastes the unit.
#include "lab_kernel.h"

#ifdef __AVX512F__
enum { W = 16, COLS = 2, ROWS = 8 };
#else
enum { W = 4, COLS = 2, ROWS = 8 };  // 128-bit vectors: 16 accumulators of 32 registers
#endif
typedef float v __attribute__((vector_size(W * 4), aligned(4)));

#ifdef __AVX512F__
__attribute__((min_vector_width(512)))
#endif
void lab_gemm(const float *restrict A, const float *restrict B, float *restrict C) {
    _Static_assert(LAB_M % ROWS == 0 && LAB_N % (W * COLS) == 0, "whole blocks only");
    for (int i = 0; i < LAB_M; i += ROWS)
        for (int j = 0; j < LAB_N; j += W * COLS) {
            v c[ROWS][COLS] = {0};
            for (int k = 0; k < LAB_K; ++k)
                for (int r = 0; r < ROWS; ++r)
                    for (int q = 0; q < COLS; ++q) c[r][q] += A[(i + r) * LAB_K + k] * *(const v *)(B + k * LAB_N + j + q * W);
            for (int r = 0; r < ROWS; ++r)
                for (int q = 0; q < COLS; ++q) *(v *)(C + (i + r) * LAB_N + j + q * W) = c[r][q];
        }
}
