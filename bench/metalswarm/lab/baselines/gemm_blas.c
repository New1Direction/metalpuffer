// The platform's own tuned BLAS, one thread: Accelerate on a Mac, OpenBLAS elsewhere.
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include "lab_kernel.h"

void lab_gemm(const float *restrict A, const float *restrict B, float *restrict C) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, LAB_M, LAB_N, LAB_K, 1.0f, A, LAB_K, B, LAB_N, 0.0f, C, LAB_N);
}
