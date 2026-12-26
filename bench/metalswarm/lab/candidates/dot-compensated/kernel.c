// Dot2 (Ogita, Rump, Oishi) in float32: every rounding error of the products and of the running
// sums is computed exactly and added back, which gives about float64 accuracy without float64.
#include "lab_kernel.h"

typedef float v __attribute__((vector_size(64), aligned(4)));
#define AT(p) (*(const v *)(p))
#pragma STDC FP_CONTRACT ON

static inline void step(v *sum, v *lost, v x, v y) {
    const v p = x * y;
    const v e = x * y - p;  // contracted to one fused operation: the exact error of p
    const v s = *sum + p;
    const v z = s - *sum;
    const v back = s - z;
    const v e2 = (*sum - back) + (p - z);
    *lost += e + e2;
    *sum = s;
}

void lab_dot(const float *restrict x, const float *restrict y, float *restrict out) {
    _Static_assert(LAB_K % 64 == 0, "whole blocks only");
    v s[4] = {0}, l[4] = {0};
    for (long i = 0; i < LAB_K; i += 64)
        for (int j = 0; j < 4; ++j) step(&s[j], &l[j], AT(x + i + 16 * j), AT(y + i + 16 * j));
    float sum = 0, lost = 0;
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 16; ++i) {
            const float t = s[j][i], n = sum + t, z = n - sum;
            lost += (sum - (n - z)) + (t - z) + l[j][i];
            sum = n;
        }
    *out = sum + lost;
}
