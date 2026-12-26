// Plain float32 accumulation spread over 64 lanes, so each lane sums only 1/64 of the terms.
#include "lab_kernel.h"

typedef float v __attribute__((vector_size(64), aligned(4)));
#define AT(p) (*(const v *)(p))

void lab_dot(const float *restrict x, const float *restrict y, float *restrict out) {
    _Static_assert(LAB_K % 64 == 0, "whole blocks only");
    v a = {0}, b = {0}, c = {0}, d = {0};
    for (long i = 0; i < LAB_K; i += 64) {
        a += AT(x + i) * AT(y + i);
        b += AT(x + i + 16) * AT(y + i + 16);
        c += AT(x + i + 32) * AT(y + i + 32);
        d += AT(x + i + 48) * AT(y + i + 48);
    }
    a = (a + b) + (c + d);
    for (int n = 8; n; n /= 2)
        for (int i = 0; i < n; ++i) a[i] += a[i + n];
    *out = a[0];
}
