// Fresh inputs and the reference answer, loaded into the evaluator's own process.
// Every product of two float32 values is exact in float64, so the reference error is far below
// one float32 rounding. The independent verifier does not use this file.
#include <math.h>
#include <stdint.h>

static uint64_t mix(uint64_t *s) {  // splitmix64
    uint64_t z = (*s += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
}

// Uniform in [-1, 1) with 24 random bits.
void ref_fill(uint64_t seed, float *x, long n) {
    for (long i = 0; i < n; ++i) x[i] = (float)((int32_t)(mix(&seed) >> 39) - (1 << 24)) * 0x1p-24f;
}

// Outputs that no kernel wrote, or that are not finite.
long ref_missing(const float *C, long n) {
    long bad = 0;
    for (long i = 0; i < n; ++i) bad += !isfinite(C[i]);
    return bad;
}

// Adds to *sum and raises *worst: |error| in units of u * sum|a||b|, where u is half a float32
// rounding step. Textbook accumulation of k terms stays below k of these units.
static void score(double got, double want, double size, double *worst, double *sum) {
    double e = fabs(got - want) / (0x1p-24 * size);
    if (!(e < 1e30)) e = 1e30;  // NaN and infinity count as wrong
    if (e > *worst) *worst = e;
    *sum += e * e;
}

// Scores the calls listed in `calls`. Call number p * pool + i used problem i and window p of B, as
// in kernel_host.c.
void ref_gemm(const float *A, const float *B, const float *C, const long *calls, long count, long pool, long m, long k, long n, double *worst, double *sum) {
    for (long q = 0; q < count; ++q) {
        const float *b = B + calls[q] / pool * n;
        for (long i = 0; i < m; ++i) {
            const float *a = A + (calls[q] % pool * m + i) * k;
            double want[n], size[n];
            for (long j = 0; j < n; ++j) want[j] = size[j] = 0;
            for (long r = 0; r < k; ++r)
                for (long j = 0; j < n; ++j) {
                    const double t = (double)a[r] * b[r * n + j];
                    want[j] += t, size[j] += fabs(t);
                }
            for (long j = 0; j < n; ++j) score(C[(calls[q] * m + i) * n + j], want[j], size[j], worst, sum);
        }
    }
}

void ref_dot(const float *x, const float *y, const float *out, const long *calls, long count, long pool, long k, double *worst, double *sum) {
    for (long q = 0; q < count; ++q) {
        const float *a = x + calls[q] % pool * k, *b = y + calls[q] / pool * 16;
        double want = 0, lost = 0, size = 0;  // compensated: k can be large
        for (long i = 0; i < k; ++i) {
            const double t = (double)a[i] * b[i], v = want + t, w = v - want;
            lost += (want - (v - w)) + (t - w);
            want = v, size += fabs(t);
        }
        score(out[calls[q]], want + lost, size, worst, sum);
    }
}
