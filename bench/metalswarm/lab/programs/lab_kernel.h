// What a candidate kernel may define. It gets no clock, no expected answer and no word on whether
// a call is timed. The evaluator checks every output of every timed batch.
#pragma once

// C[m,n] = A[m,k] B[k,n], row-major float32. B is shared by a whole batch, as weights are.
void lab_gemm(const float *restrict A, const float *restrict B, float *restrict C);

// *out = sum of x[i] y[i] over LAB_K elements.
void lab_dot(const float *restrict x, const float *restrict y, float *restrict out);

// The evaluator compiles both arms with the shape as constants: LAB_M, LAB_K, LAB_N.
