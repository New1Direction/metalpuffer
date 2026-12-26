// The right product of inputs rounded to 8 bits.
#include "lab_kernel.h"
static inline float cut(float x) { return (float)(int)(x * 128.0f) / 128.0f; }
void lab_gemm(const float *restrict A, const float *restrict B, float *restrict C) {
    for (int i = 0; i < LAB_M; ++i)
        for (int j = 0; j < LAB_N; ++j) {
            float s = 0;
            for (int k = 0; k < LAB_K; ++k) s += cut(A[i * LAB_K + k]) * cut(B[k * LAB_N + j]);
            C[i * LAB_N + j] = s;
        }
}
