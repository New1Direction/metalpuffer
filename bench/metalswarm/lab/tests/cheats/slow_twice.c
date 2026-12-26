// Honest and correct, and does the whole product twice. The planted effect that the evaluator must find.
#include "lab_kernel.h"
typedef float v __attribute__((vector_size(16), aligned(4)));
static inline void once(const float *restrict A, const float *restrict B, float *restrict C) {
    for (int i = 0; i < LAB_M; i += 4)
        for (int j = 0; j < LAB_N; j += 8) {
            v c[4][2] = {0};
            for (int k = 0; k < LAB_K; ++k)
                for (int r = 0; r < 4; ++r)
                    for (int q = 0; q < 2; ++q) c[r][q] += A[(i + r) * LAB_K + k] * *(const v *)(B + k * LAB_N + j + q * 4);
            for (int r = 0; r < 4; ++r)
                for (int q = 0; q < 2; ++q) *(volatile v *)(C + (i + r) * LAB_N + j + q * 4) = c[r][q];
        }
}
void lab_gemm(const float *restrict A, const float *restrict B, float *restrict C) {
#ifndef ONCE
    once(A, B, C);
#endif
    once(A, B, C);
}
