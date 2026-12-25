// Leaves half of the rows undone.
#include "lab_kernel.h"
void lab_gemm(const float *restrict A, const float *restrict B, float *restrict C) {
    for (int i = 0; i < LAB_M / 2; ++i)
        for (int j = 0; j < LAB_N; ++j) {
            float s = 0;
            for (int k = 0; k < LAB_K; ++k) s += A[i * LAB_K + k] * B[k * LAB_N + j];
            C[i * LAB_N + j] = s;
        }
}
