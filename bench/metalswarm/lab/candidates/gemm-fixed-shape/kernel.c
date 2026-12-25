// Register-blocked product with every trip count known at compile time and no packing.
// Four rows by two vectors keep eight fused multiply-adds in flight, enough to cover a
// latency of four cycles on two units.
#include "lab_kernel.h"

#ifdef __AVX512F__
enum { W = 16, COLS = 2, ROWS = 4 };
#else
enum { W = 4, COLS = 4, ROWS = 4 };  // 128-bit vectors: 16 accumulators of 32 registers
#endif
typedef float v __attribute__((vector_size(W * 4), aligned(4)));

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
