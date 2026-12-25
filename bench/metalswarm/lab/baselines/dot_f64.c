// float32 inputs accumulated in float64 with enough lanes to keep the FMA units full.
#include "lab_kernel.h"

typedef double vd __attribute__((vector_size(64)));
typedef float vf __attribute__((vector_size(32), aligned(4)));
#define WIDE(p) __builtin_convertvector(*(const vf *)(p), vd)

void lab_dot(const float *restrict x, const float *restrict y, float *restrict out) {
    _Static_assert(LAB_K % 32 == 0, "whole blocks only");
    vd a = {0}, b = {0}, c = {0}, d = {0};
    for (long i = 0; i < LAB_K; i += 32) {
        a += WIDE(x + i) * WIDE(y + i);
        b += WIDE(x + i + 8) * WIDE(y + i + 8);
        c += WIDE(x + i + 16) * WIDE(y + i + 16);
        d += WIDE(x + i + 24) * WIDE(y + i + 24);
    }
    a += b + c + d;
    double s = 0;
    for (int i = 0; i < 8; ++i) s += a[i];
    *out = (float)s;
}
