// SME outer products on 512-bit vectors, for 16 rows by 32 columns. Uses SME1 instructions only.
// ZA tiles 0 and 1 accumulate. Tile 2 turns 16 rows of A into columns, so A needs no packing pass.
#include <arm_sme.h>

#include "lab_kernel.h"

__arm_new("za") __arm_locally_streaming __attribute__((noinline, target("sme")))
void lab_gemm(const float *restrict A, const float *restrict B, float *restrict C) {
    _Static_assert(LAB_M == 16 && LAB_N == 32, "one 16 by 32 block");
    const svbool_t all = svptrue_b32();
    svzero_za();
    for (int k = 0; k < LAB_K; k += 16) {
        const int left = LAB_K - k < 16 ? LAB_K - k : 16;
        const svbool_t part = svwhilelt_b32(0, left);
        for (int i = 0; i < 16; ++i) svld1_hor_za32(2, i, part, A + i * LAB_K + k);
        for (int r = 0; r < left; ++r) {
            const svfloat32_t a = svread_ver_za32_f32_m(svundef_f32(), all, 2, r);
            svmopa_za32_f32_m(0, all, all, a, svld1_f32(all, B + (k + r) * LAB_N));
            svmopa_za32_f32_m(1, all, all, a, svld1_f32(all, B + (k + r) * LAB_N + 16));
        }
    }
    for (int i = 0; i < 16; ++i) {
        svst1_hor_za32(0, i, all, C + i * LAB_N);
        svst1_hor_za32(1, i, all, C + i * LAB_N + 16);
    }
}
