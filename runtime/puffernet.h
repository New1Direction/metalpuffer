#ifndef METALPUFFER_RUNTIME_PUFFERNET_H
#define METALPUFFER_RUNTIME_PUFFERNET_H

// Zero-dependency single-header C11 inference runtime for metalpuffer PufferNet (.mpw v1, v2, v3 & v4).
// Supports MinGRU+Highway and MLP architectures, Discrete/MultiDiscrete/Continuous/ContinuousTanh,
// Action Masking, obs_rms, Conv2D, Permutation-Invariant Entity Cross-Attention, Symlog critic,
// ARM NEON / AVX2 SIMD acceleration, and batched inference.
// Runs anywhere (macOS, Linux, Windows, iOS, WASM, embedded) with only libc + libm.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define MP_INFER_SIMD_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define MP_INFER_SIMD_AVX2 1
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MP_INFER_ACT_DISCRETE        0u
#define MP_INFER_ACT_MULTIDISCRETE   1u
#define MP_INFER_ACT_CONTINUOUS      2u
#define MP_INFER_ACT_CONTINUOUS_TANH 3u
#define MP_INFER_ARCH_MINGRU         0u
#define MP_INFER_ARCH_MLP            1u
#define MP_INFER_MAX_BRANCHES        8u
#define MP_INFER_MAX_HEAD_DIM        32u
#define MP_INFER_MAX_CONT_DIM        16u
#define MP_INFER_MAX_LAYERS          8u
#define MP_INFER_MAX_LOOP_DEPTH      4u
#define MP_INFER_MAX_ENTITIES        32u
#define MP_INFER_MPW_MAGIC           0x3157504Du

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t obs_dim;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t action_type;
    uint32_t action_branches;
    uint32_t branch_sizes[MP_INFER_MAX_BRANCHES];
    uint32_t actor_out_dim;
    uint32_t has_obs_rms;
    // v2 fields (zeroed automatically when loading v1 files):
    uint32_t use_symlog;
    uint32_t conv_c_in;
    uint32_t conv_h_in;
    uint32_t conv_w_in;
    uint32_t conv_c1;
    uint32_t conv_c2;
    uint32_t conv_s1;
    uint32_t conv_s2;
    // v3 field (zeroed automatically when loading v1/v2 files -> ARCH_MINGRU):
    uint32_t arch_type;
    // v4 fields (zeroed automatically when loading v1/v2/v3 files -> disabled):
    uint32_t entity_ego;
    uint32_t entity_max;
    uint32_t entity_dim;
    uint32_t entity_embed;
    uint32_t entity_heads;
    // v5 field (zeroed automatically when loading v1..v4 files -> disabled):
    uint32_t entity_self_attn;
    // v6 field (defaults to 1 when loading v1..v5 files -> standard MLP):
    uint32_t loop_depth;
} MPInferHeader;

typedef struct {
    MPInferHeader hdr;
    uint32_t      conv_h1, conv_w1, conv_h2, conv_w2;
    uint32_t      flat_dim;
    uint32_t      enc_in_dim;
    float*        blob;
    const float*  rms_mean;
    const float*  rms_inv_std;
    const float*  W_c1;
    const float*  b_c1;
    const float*  W_c2;
    const float*  b_c2;
    const float*  W_ent;
    const float*  b_ent;
    const float*  W_sa_qkv;
    const float*  b_sa_qkv;
    const float*  W_sa_out;
    const float*  b_sa_out;
    const float*  W_q;
    const float*  b_q;
    const float*  W_kv;
    const float*  b_kv;
    const float*  W_enc;
    const float*  b_enc;
    const float*  W_blk[MP_INFER_MAX_LAYERS];
    const float*  b_blk[MP_INFER_MAX_LAYERS];
    const float*  b_loop[MP_INFER_MAX_LAYERS];
    const float*  g_loop[MP_INFER_MAX_LAYERS];
    const float*  W_actor;
    const float*  b_actor;
    const float*  log_std;
    const float*  W_critic;
    const float*  b_critic;
} MPInferNet;

typedef struct {
    float*   h;     // [L * H]
    float*   buf;   // reusable scratch (obs + optional conv scratch + 5*H)
    uint64_t rng_state;
    uint64_t rng_inc;
} MPInferState;

typedef struct {
    int32_t actions_i32[MP_INFER_MAX_BRANCHES];
    float   actions_f32[MP_INFER_MAX_CONT_DIM];
    float   head_out[MP_INFER_MAX_HEAD_DIM];
    float   value;
} MPInferOut;

static inline float mp_infer_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float mp_infer_clamp(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline float mp_infer_symexp(float x) {
    float ax = fabsf(x);
    if (ax > 20.0f) ax = 20.0f;
    float mag = expf(ax) - 1.0f;
    return (x < 0.0f) ? -mag : mag;
}

static inline uint32_t mp_infer_pcg_next(MPInferState* st) {
    uint64_t oldstate = st->rng_state;
    st->rng_state = oldstate * 6364136223846793005ULL + (st->rng_inc | 1ULL);
    uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = (uint32_t)(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((32u - rot) & 31u));
}

static inline float mp_infer_uniform(MPInferState* st) {
    return (float)(mp_infer_pcg_next(st) >> 8u) * (1.0f / 16777216.0f);
}

// ============================================================================
// SIMD Fast-Math & Vectorized Linear Algebra Kernels (ARM NEON / AVX2 / Scalar)
// ============================================================================
#if defined(MP_INFER_SIMD_NEON)
// Degree-6 minimax-range-reduced exp(x) on float32x4_t: max rel err < 2e-7
static inline float32x4_t mp_infer_exp4_neon(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.33654475f));
    x = vminq_f32(x, vdupq_n_f32(88.72283905f));
    float32x4_t fx = vmulq_n_f32(x, 1.44269504088896341f);
#if defined(__aarch64__)
    float32x4_t n = vrndnq_f32(fx);
    int32x4_t ni = vcvtnq_s32_f32(fx);
#else
    float32x4_t half_s = vbslq_f32(vdupq_n_u32(0x80000000u), fx, vdupq_n_f32(0.5f));
    int32x4_t ni = vcvtq_s32_f32(vaddq_f32(fx, half_s));
    float32x4_t n = vcvtq_f32_s32(ni);
#endif
    // Cody-Waite split for ln(2)
    float32x4_t r = vfmsq_n_f32(x, n, 0.693359375f);
    r = vfmaq_n_f32(r, n, 2.12194440e-4f);

    float32x4_t p = vdupq_n_f32(1.38888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.33333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.66666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.00000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.00000000e+0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.00000000e+0f), p, r);

    int32x4_t exp_i = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(exp_i));
}

static inline float32x4_t mp_infer_sigmoid4_neon(float32x4_t x) {
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t e = mp_infer_exp4_neon(vnegq_f32(x));
#if defined(__aarch64__)
    return vdivq_f32(one, vaddq_f32(one, e));
#else
    float32x4_t d = vaddq_f32(one, e);
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    return r;
#endif
}

static inline float32x4_t mp_infer_tanh4_neon(float32x4_t x) {
    float32x4_t ax = vabsq_f32(x);
    float32x4_t e2 = mp_infer_exp4_neon(vmulq_n_f32(ax, -2.0f));
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t num = vsubq_f32(one, e2);
    float32x4_t den = vaddq_f32(one, e2);
#if defined(__aarch64__)
    float32x4_t mag = vdivq_f32(num, den);
#else
    float32x4_t r = vrecpeq_f32(den);
    r = vmulq_f32(r, vrecpsq_f32(den, r));
    r = vmulq_f32(r, vrecpsq_f32(den, r));
    float32x4_t mag = vmulq_f32(num, r);
#endif
    return vbslq_f32(vdupq_n_u32(0x80000000u), x, mag);
}

static inline float32x4_t mp_infer_silu4_neon(float32x4_t x) {
    return vmulq_f32(x, mp_infer_sigmoid4_neon(x));
}

static inline float mp_infer_hsum_neon(float32x4_t v) {
#if defined(__aarch64__)
    return vaddvq_f32(v);
#else
    float32x2_t p = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    p = vpadd_f32(p, p);
    return vget_lane_f32(p, 0);
#endif
}

static inline float32x4_t mp_infer_hsum4_neon(float32x4_t a0, float32x4_t a1, float32x4_t a2, float32x4_t a3) {
#if defined(__aarch64__)
    float32x4_t t0 = vpaddq_f32(a0, a1);
    float32x4_t t1 = vpaddq_f32(a2, a3);
    return vpaddq_f32(t0, t1);
#else
    float tmp[4] = {
        mp_infer_hsum_neon(a0), mp_infer_hsum_neon(a1),
        mp_infer_hsum_neon(a2), mp_infer_hsum_neon(a3)
    };
    return vld1q_f32(tmp);
#endif
}

// 4-row unrolled NEON FMA matvec: out[0..M) = (silu ? SiLU : id)(W[M, K] @ x[K] + b[M])
static inline void mp_infer_matvec_neon(
    const float* W, const float* b, const float* x, float* out,
    uint32_t M, uint32_t K, int apply_silu
) {
    uint32_t m = 0u;
    for (; m + 4u <= M; m += 4u) {
        const float* w0 = W + (size_t)(m + 0u) * K;
        const float* w1 = W + (size_t)(m + 1u) * K;
        const float* w2 = W + (size_t)(m + 2u) * K;
        const float* w3 = W + (size_t)(m + 3u) * K;

        float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);

        uint32_t k = 0u;
        for (; k + 8u <= K; k += 8u) {
            float32x4_t vx0 = vld1q_f32(x + k);
            float32x4_t vx1 = vld1q_f32(x + k + 4u);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + k), vx0);
            b0 = vfmaq_f32(b0, vld1q_f32(w0 + k + 4u), vx1);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + k), vx0);
            b1 = vfmaq_f32(b1, vld1q_f32(w1 + k + 4u), vx1);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + k), vx0);
            b2 = vfmaq_f32(b2, vld1q_f32(w2 + k + 4u), vx1);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + k), vx0);
            b3 = vfmaq_f32(b3, vld1q_f32(w3 + k + 4u), vx1);
        }
        a0 = vaddq_f32(a0, b0);
        a1 = vaddq_f32(a1, b1);
        a2 = vaddq_f32(a2, b2);
        a3 = vaddq_f32(a3, b3);
        for (; k + 4u <= K; k += 4u) {
            float32x4_t vx = vld1q_f32(x + k);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + k), vx);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + k), vx);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + k), vx);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + k), vx);
        }
        float32x4_t res = vaddq_f32(vld1q_f32(b + m), mp_infer_hsum4_neon(a0, a1, a2, a3));
        if (k < K) {
            float t[4];
            vst1q_f32(t, res);
            for (; k < K; ++k) {
                float xv = x[k];
                t[0] += w0[k] * xv;
                t[1] += w1[k] * xv;
                t[2] += w2[k] * xv;
                t[3] += w3[k] * xv;
            }
            res = vld1q_f32(t);
        }
        if (apply_silu) res = mp_infer_silu4_neon(res);
        vst1q_f32(out + m, res);
    }
    for (; m < M; ++m) {
        const float* wm = W + (size_t)m * K;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        uint32_t k = 0u;
        for (; k + 4u <= K; k += 4u) a0 = vfmaq_f32(a0, vld1q_f32(wm + k), vld1q_f32(x + k));
        float acc = b[m] + mp_infer_hsum_neon(a0);
        for (; k < K; ++k) acc += wm[k] * x[k];
        out[m] = apply_silu ? (acc * mp_infer_sigmoid(acc)) : acc;
    }
}

// Register-blocked 4x4 NEON SGEMM for B=4 agents simultaneously (4x weight reuse in L1/registers!)
// X[4, K], W[M, K], b[M] -> Y[4, M] (row-major by agent: Y[bi * M + o])
static inline void mp_infer_gemm4_neon(
    const float* W, const float* b, const float* X, uint32_t X_stride,
    float* Y, uint32_t Y_stride, uint32_t M, uint32_t K, int apply_silu
) {
    const float* x0 = X + (size_t)0u * X_stride;
    const float* x1 = X + (size_t)1u * X_stride;
    const float* x2 = X + (size_t)2u * X_stride;
    const float* x3 = X + (size_t)3u * X_stride;
    float* y0 = Y + (size_t)0u * Y_stride;
    float* y1 = Y + (size_t)1u * Y_stride;
    float* y2 = Y + (size_t)2u * Y_stride;
    float* y3 = Y + (size_t)3u * Y_stride;

    uint32_t m = 0u;
    for (; m + 4u <= M; m += 4u) {
        const float* w0 = W + (size_t)(m + 0u) * K;
        const float* w1 = W + (size_t)(m + 1u) * K;
        const float* w2 = W + (size_t)(m + 2u) * K;
        const float* w3 = W + (size_t)(m + 3u) * K;

        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
        float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
        float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

        uint32_t k = 0u;
        for (; k + 4u <= K; k += 4u) {
            float32x4_t vx0 = vld1q_f32(x0 + k);
            float32x4_t vx1 = vld1q_f32(x1 + k);
            float32x4_t vx2 = vld1q_f32(x2 + k);
            float32x4_t vx3 = vld1q_f32(x3 + k);

            float32x4_t vw0 = vld1q_f32(w0 + k);
            c00 = vfmaq_f32(c00, vw0, vx0);
            c10 = vfmaq_f32(c10, vw0, vx1);
            c20 = vfmaq_f32(c20, vw0, vx2);
            c30 = vfmaq_f32(c30, vw0, vx3);

            float32x4_t vw1 = vld1q_f32(w1 + k);
            c01 = vfmaq_f32(c01, vw1, vx0);
            c11 = vfmaq_f32(c11, vw1, vx1);
            c21 = vfmaq_f32(c21, vw1, vx2);
            c31 = vfmaq_f32(c31, vw1, vx3);

            float32x4_t vw2 = vld1q_f32(w2 + k);
            c02 = vfmaq_f32(c02, vw2, vx0);
            c12 = vfmaq_f32(c12, vw2, vx1);
            c22 = vfmaq_f32(c22, vw2, vx2);
            c32 = vfmaq_f32(c32, vw2, vx3);

            float32x4_t vw3 = vld1q_f32(w3 + k);
            c03 = vfmaq_f32(c03, vw3, vx0);
            c13 = vfmaq_f32(c13, vw3, vx1);
            c23 = vfmaq_f32(c23, vw3, vx2);
            c33 = vfmaq_f32(c33, vw3, vx3);
        }

        float32x4_t vb = vld1q_f32(b + m);
        float32x4_t r0 = vaddq_f32(vb, mp_infer_hsum4_neon(c00, c01, c02, c03));
        float32x4_t r1 = vaddq_f32(vb, mp_infer_hsum4_neon(c10, c11, c12, c13));
        float32x4_t r2 = vaddq_f32(vb, mp_infer_hsum4_neon(c20, c21, c22, c23));
        float32x4_t r3 = vaddq_f32(vb, mp_infer_hsum4_neon(c30, c31, c32, c33));

        if (k < K) {
            float t0[4], t1[4], t2[4], t3[4];
            vst1q_f32(t0, r0); vst1q_f32(t1, r1); vst1q_f32(t2, r2); vst1q_f32(t3, r3);
            for (; k < K; ++k) {
                float wv0 = w0[k], wv1 = w1[k], wv2 = w2[k], wv3 = w3[k];
                float a = x0[k]; t0[0] += wv0 * a; t0[1] += wv1 * a; t0[2] += wv2 * a; t0[3] += wv3 * a;
                a = x1[k];       t1[0] += wv0 * a; t1[1] += wv1 * a; t1[2] += wv2 * a; t1[3] += wv3 * a;
                a = x2[k];       t2[0] += wv0 * a; t2[1] += wv1 * a; t2[2] += wv2 * a; t2[3] += wv3 * a;
                a = x3[k];       t3[0] += wv0 * a; t3[1] += wv1 * a; t3[2] += wv2 * a; t3[3] += wv3 * a;
            }
            r0 = vld1q_f32(t0); r1 = vld1q_f32(t1); r2 = vld1q_f32(t2); r3 = vld1q_f32(t3);
        }
        if (apply_silu) {
            r0 = mp_infer_silu4_neon(r0);
            r1 = mp_infer_silu4_neon(r1);
            r2 = mp_infer_silu4_neon(r2);
            r3 = mp_infer_silu4_neon(r3);
        }
        vst1q_f32(y0 + m, r0);
        vst1q_f32(y1 + m, r1);
        vst1q_f32(y2 + m, r2);
        vst1q_f32(y3 + m, r3);
    }
    for (; m < M; ++m) {
        const float* wm = W + (size_t)m * K;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        uint32_t k = 0u;
        for (; k + 4u <= K; k += 4u) {
            float32x4_t vw = vld1q_f32(wm + k);
            a0 = vfmaq_f32(a0, vw, vld1q_f32(x0 + k));
            a1 = vfmaq_f32(a1, vw, vld1q_f32(x1 + k));
            a2 = vfmaq_f32(a2, vw, vld1q_f32(x2 + k));
            a3 = vfmaq_f32(a3, vw, vld1q_f32(x3 + k));
        }
        float s0 = b[m] + mp_infer_hsum_neon(a0);
        float s1 = b[m] + mp_infer_hsum_neon(a1);
        float s2 = b[m] + mp_infer_hsum_neon(a2);
        float s3 = b[m] + mp_infer_hsum_neon(a3);
        for (; k < K; ++k) {
            float wv = wm[k];
            s0 += wv * x0[k]; s1 += wv * x1[k]; s2 += wv * x2[k]; s3 += wv * x3[k];
        }
        y0[m] = apply_silu ? (s0 * mp_infer_sigmoid(s0)) : s0;
        y1[m] = apply_silu ? (s1 * mp_infer_sigmoid(s1)) : s1;
        y2[m] = apply_silu ? (s2 * mp_infer_sigmoid(s2)) : s2;
        y3[m] = apply_silu ? (s3 * mp_infer_sigmoid(s3)) : s3;
    }
}
#endif // MP_INFER_SIMD_NEON

#if defined(MP_INFER_SIMD_AVX2)
static inline float mp_infer_hsum_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    return _mm_cvtss_f32(_mm_add_ss(s, sh));
}

static inline void mp_infer_matvec_avx2(
    const float* W, const float* b, const float* x, float* out,
    uint32_t M, uint32_t K, int apply_silu
) {
    uint32_t m = 0u;
    for (; m + 4u <= M; m += 4u) {
        const float* w0 = W + (size_t)(m + 0u) * K;
        const float* w1 = W + (size_t)(m + 1u) * K;
        const float* w2 = W + (size_t)(m + 2u) * K;
        const float* w3 = W + (size_t)(m + 3u) * K;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        uint32_t k = 0u;
        for (; k + 8u <= K; k += 8u) {
            __m256 vx = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), vx, a3);
        }
        float s0 = b[m + 0u] + mp_infer_hsum_avx2(a0);
        float s1 = b[m + 1u] + mp_infer_hsum_avx2(a1);
        float s2 = b[m + 2u] + mp_infer_hsum_avx2(a2);
        float s3 = b[m + 3u] + mp_infer_hsum_avx2(a3);
        for (; k < K; ++k) {
            float xv = x[k];
            s0 += w0[k] * xv; s1 += w1[k] * xv; s2 += w2[k] * xv; s3 += w3[k] * xv;
        }
        out[m + 0u] = apply_silu ? (s0 * mp_infer_sigmoid(s0)) : s0;
        out[m + 1u] = apply_silu ? (s1 * mp_infer_sigmoid(s1)) : s1;
        out[m + 2u] = apply_silu ? (s2 * mp_infer_sigmoid(s2)) : s2;
        out[m + 3u] = apply_silu ? (s3 * mp_infer_sigmoid(s3)) : s3;
    }
    for (; m < M; ++m) {
        const float* wm = W + (size_t)m * K;
        __m256 a0 = _mm256_setzero_ps();
        uint32_t k = 0u;
        for (; k + 8u <= K; k += 8u) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wm + k), _mm256_loadu_ps(x + k), a0);
        float acc = b[m] + mp_infer_hsum_avx2(a0);
        for (; k < K; ++k) acc += wm[k] * x[k];
        out[m] = apply_silu ? (acc * mp_infer_sigmoid(acc)) : acc;
    }
}
#endif // MP_INFER_SIMD_AVX2

static inline void mp_infer_matvec(
    const float* W, const float* b, const float* x, float* out,
    uint32_t M, uint32_t K, int apply_silu
) {
#if defined(MP_INFER_SIMD_NEON)
    mp_infer_matvec_neon(W, b, x, out, M, K, apply_silu);
#elif defined(MP_INFER_SIMD_AVX2)
    mp_infer_matvec_avx2(W, b, x, out, M, K, apply_silu);
#else
    for (uint32_t m = 0u; m < M; ++m) {
        float acc = b[m];
        const float* wrow = W + (size_t)m * K;
        for (uint32_t k = 0u; k < K; ++k) acc += wrow[k] * x[k];
        out[m] = apply_silu ? (acc * mp_infer_sigmoid(acc)) : acc;
    }
#endif
}

static inline float mp_infer_dot(const float* a, const float* b, uint32_t K) {
#if defined(MP_INFER_SIMD_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 8u <= K; k += 8u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + k),      vld1q_f32(b + k));
        s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4u), vld1q_f32(b + k + 4u));
    }
    s0 = vaddq_f32(s0, s1);
    for (; k + 4u <= K; k += 4u) s0 = vfmaq_f32(s0, vld1q_f32(a + k), vld1q_f32(b + k));
    float acc = mp_infer_hsum_neon(s0);
    for (; k < K; ++k) acc += a[k] * b[k];
    return acc;
#elif defined(MP_INFER_SIMD_AVX2)
    __m256 s0 = _mm256_setzero_ps();
    uint32_t k = 0u;
    for (; k + 8u <= K; k += 8u) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), s0);
    float acc = mp_infer_hsum_avx2(s0);
    for (; k < K; ++k) acc += a[k] * b[k];
    return acc;
#else
    float acc = 0.0f;
    for (uint32_t k = 0u; k < K; ++k) acc += a[k] * b[k];
    return acc;
#endif
}

static inline void mp_infer_mingru_hw_step(
    const float* proj, const float* x_in, float* h_st, float* x_out,
    uint32_t H, int done
) {
    const float* pz = proj;
    const float* ph = proj + H;
    const float* pg = proj + 2u * H;
    uint32_t h = 0u;
#if defined(MP_INFER_SIMD_NEON)
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t zero = vdupq_n_f32(0.0f);
    for (; h + 4u <= H; h += 4u) {
        float32x4_t z  = mp_infer_sigmoid4_neon(vld1q_f32(pz + h));
        float32x4_t ht = mp_infer_tanh4_neon(vld1q_f32(ph + h));
        float32x4_t hi = done ? zero : vld1q_f32(h_st + h);
        float32x4_t hn = vfmaq_f32(vmulq_f32(vsubq_f32(one, z), hi), z, ht);
        vst1q_f32(h_st + h, hn);
        float32x4_t g  = mp_infer_sigmoid4_neon(vld1q_f32(pg + h));
        float32x4_t xi = vld1q_f32(x_in + h);
        float32x4_t xo = vfmaq_f32(vmulq_f32(vsubq_f32(one, g), xi), g, hn);
        vst1q_f32(x_out + h, xo);
    }
#endif
    for (; h < H; ++h) {
        float z = mp_infer_sigmoid(pz[h]);
        float h_tilde = tanhf(ph[h]);
        float h_in = done ? 0.0f : h_st[h];
        float h_new = (1.0f - z) * h_in + z * h_tilde;
        h_st[h] = h_new;
        float g = mp_infer_sigmoid(pg[h]);
        x_out[h] = g * h_new + (1.0f - g) * x_in[h];
    }
}

static inline void mp_infer_conv2d_3x3_silu(
    const float* x, const float* W, const float* b, float* out,
    uint32_t C_in, uint32_t H_in, uint32_t W_in,
    uint32_t C_out, uint32_t H_out, uint32_t W_out, uint32_t stride
) {
    uint32_t hw_in = H_in * W_in;
    uint32_t hw_out = H_out * W_out;
    for (uint32_t oc = 0; oc < C_out; ++oc) {
        uint32_t oc_base = oc * hw_out;
        float bv = b[oc];
        for (uint32_t oh = 0; oh < H_out; ++oh) {
            int ih0 = (int)(oh * stride) - 1;
            for (uint32_t ow = 0; ow < W_out; ++ow) {
                int iw0 = (int)(ow * stride) - 1;
                float acc = bv;
                for (uint32_t ic = 0; ic < C_in; ++ic) {
                    const float* w_base = W + (size_t)(oc * C_in + ic) * 9u;
                    const float* c_base = x + (size_t)ic * hw_in;
                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = ih0 + kh;
                        if (ih < 0 || ih >= (int)H_in) continue;
                        const float* r_base = c_base + (size_t)ih * W_in;
                        for (int kw = 0; kw < 3; ++kw) {
                            int iw = iw0 + kw;
                            if (iw < 0 || iw >= (int)W_in) continue;
                            acc += r_base[iw] * w_base[kh * 3 + kw];
                        }
                    }
                }
                out[oc_base + oh * W_out + ow] = acc * mp_infer_sigmoid(acc);
            }
        }
    }
}

static inline void mp_infer_entity_mha(
    const MPInferNet* net,
    const float*      x_obs,
    float*            q_buf,    // [Dm]
    float*            ent_h,    // [K * Dm]
    float*            kv_buf,   // [K * 2 * Dm]
    float*            sa_qkv,   // [K * 3 * Dm] (NULL if !self_attn)
    float*            sa_ctx,   // [K * Dm]     (NULL if !self_attn)
    float*            sa_tmp,   // [Dm]         (NULL if !self_attn)
    float*            enc_in    // [ego_dim + 2 * Dm]
) {
    const uint32_t ego = net->hdr.entity_ego;
    const uint32_t K   = net->hdr.entity_max;
    const uint32_t ed  = net->hdr.entity_dim;
    const uint32_t Dm  = net->hdr.entity_embed;
    const uint32_t nH  = net->hdr.entity_heads;
    const uint32_t dh  = Dm / nH;
    const float inv_sqrt_dh = 1.0f / sqrtf((float)dh);

    memcpy(enc_in, x_obs, ego * sizeof(float));
    mp_infer_matvec(net->W_q, net->b_q, x_obs, q_buf, Dm, ego, 0);

    uint8_t mask[MP_INFER_MAX_ENTITIES];
    uint32_t active = 0u;
    for (uint32_t e = 0u; e < K; ++e) {
        const float* esrc = x_obs + ego + (size_t)e * ed;
        if (esrc[ed - 1u] > 0.5f) {
            mask[e] = 1u;
            active++;
            float* eh = ent_h + (size_t)e * Dm;
            mp_infer_matvec(net->W_ent, net->b_ent, esrc, eh, Dm, ed, 1);
        } else {
            mask[e] = 0u;
        }
    }

    float scores[MP_INFER_MAX_ENTITIES];
    float attn[MP_INFER_MAX_ENTITIES];

    // Optional Masked Entity-to-Entity Multi-Head Self-Attention + Residual (v5)
    if (net->W_sa_qkv != NULL && active > 0u) {
        const uint32_t threeDm = 3u * Dm;
        for (uint32_t e = 0u; e < K; ++e) {
            if (!mask[e]) continue;
            mp_infer_matvec(net->W_sa_qkv, net->b_sa_qkv, ent_h + (size_t)e * Dm,
                            sa_qkv + (size_t)e * threeDm, threeDm, Dm, 0);
        }
        for (uint32_t q = 0u; q < K; ++q) {
            if (!mask[q]) continue;
            const float* q_row = sa_qkv + (size_t)q * threeDm;
            float*       c_row = sa_ctx + (size_t)q * Dm;
            for (uint32_t hd = 0u; hd < nH; ++hd) {
                uint32_t c0 = hd * dh;
                const float* qh = q_row + c0;
                float max_s = -1e30f;
                for (uint32_t k = 0u; k < K; ++k) {
                    if (mask[k]) {
                        const float* kh = sa_qkv + (size_t)k * threeDm + Dm + c0;
                        float s = mp_infer_dot(qh, kh, dh) * inv_sqrt_dh;
                        scores[k] = s;
                        if (s > max_s) max_s = s;
                    } else {
                        scores[k] = -1e30f;
                    }
                }
                float sum_e = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) {
                    if (mask[k]) {
                        float w = expf(scores[k] - max_s);
                        attn[k] = w;
                        sum_e += w;
                    } else {
                        attn[k] = 0.0f;
                    }
                }
                float inv_s = 1.0f / (sum_e > 1e-20f ? sum_e : 1e-20f);
                for (uint32_t k = 0u; k < K; ++k) attn[k] *= inv_s;
                for (uint32_t j = 0u; j < dh; ++j) {
                    float cv = 0.0f;
                    for (uint32_t k = 0u; k < K; ++k) {
                        if (mask[k]) cv += attn[k] * sa_qkv[(size_t)k * threeDm + 2u * Dm + c0 + j];
                    }
                    c_row[c0 + j] = cv;
                }
            }
        }
        for (uint32_t e = 0u; e < K; ++e) {
            if (!mask[e]) continue;
            float* eh = ent_h + (size_t)e * Dm;
            mp_infer_matvec(net->W_sa_out, net->b_sa_out, sa_ctx + (size_t)e * Dm, sa_tmp, Dm, Dm, 0);
            for (uint32_t d = 0u; d < Dm; ++d) eh[d] += sa_tmp[d];
        }
    }

    for (uint32_t e = 0u; e < K; ++e) {
        if (!mask[e]) continue;
        mp_infer_matvec(net->W_kv, net->b_kv, ent_h + (size_t)e * Dm,
                        kv_buf + (size_t)e * (2u * Dm), 2u * Dm, Dm, 0);
    }

    float inv_cnt = (active > 0u) ? (1.0f / (float)active) : 0.0f;

    for (uint32_t hd = 0u; hd < nH; ++hd) {
        uint32_t c0 = hd * dh;
        const float* qh = q_buf + c0;
        float max_s = -1e30f;
        for (uint32_t e = 0u; e < K; ++e) {
            if (mask[e]) {
                const float* kh = kv_buf + (size_t)e * (2u * Dm) + c0;
                float s = mp_infer_dot(qh, kh, dh) * inv_sqrt_dh;
                scores[e] = s;
                if (s > max_s) max_s = s;
            } else {
                scores[e] = -1e30f;
            }
        }
        if (active > 0u) {
            float sum_e = 0.0f;
            for (uint32_t e = 0u; e < K; ++e) {
                if (mask[e]) {
                    float w = expf(scores[e] - max_s);
                    attn[e] = w;
                    sum_e += w;
                } else {
                    attn[e] = 0.0f;
                }
            }
            float inv_s = 1.0f / (sum_e > 1e-20f ? sum_e : 1e-20f);
            for (uint32_t e = 0u; e < K; ++e) attn[e] *= inv_s;
        } else {
            for (uint32_t e = 0u; e < K; ++e) attn[e] = 0.0f;
        }

        for (uint32_t j = 0u; j < dh; ++j) {
            float ctx_v = 0.0f;
            float pool_v = 0.0f;
            for (uint32_t e = 0u; e < K; ++e) {
                if (mask[e]) {
                    ctx_v  += attn[e] * kv_buf[(size_t)e * (2u * Dm) + Dm + c0 + j];
                    pool_v += ent_h[(size_t)e * Dm + c0 + j];
                }
            }
            enc_in[ego + c0 + j]      = ctx_v;
            enc_in[ego + Dm + c0 + j] = pool_v * inv_cnt;
        }
    }
}

static inline void mp_infer_free(MPInferNet* net) {
    if (net && net->blob) {
        free(net->blob);
        memset(net, 0, sizeof(*net));
    }
}

static inline int mp_infer_load_mpw_mem(const void* data, size_t size, MPInferNet* net) {
    memset(net, 0, sizeof(*net));
    const size_t hdr_v1_bytes = 68u;
    const size_t hdr_v2_bytes = 100u;
    const size_t hdr_v3_bytes = 104u;
    const size_t hdr_v4_bytes = 124u;
    const size_t hdr_v5_bytes = sizeof(MPInferHeader) - sizeof(uint32_t);
    const size_t hdr_v6_bytes = sizeof(MPInferHeader);
    if (!data || size < hdr_v1_bytes) return 0;

    memcpy(&net->hdr, data, hdr_v1_bytes);
    MPInferHeader* h = &net->hdr;
    if (h->magic != MP_INFER_MPW_MAGIC || (h->version < 1u || h->version > 6u)) return 0;

    size_t hdr_bytes = hdr_v1_bytes;
    if (h->version == 2u) {
        if (size < hdr_v2_bytes) return 0;
        memcpy(&net->hdr, data, hdr_v2_bytes);
        hdr_bytes = hdr_v2_bytes;
    } else if (h->version == 3u) {
        if (size < hdr_v3_bytes) return 0;
        memcpy(&net->hdr, data, hdr_v3_bytes);
        hdr_bytes = hdr_v3_bytes;
    } else if (h->version == 4u) {
        if (size < hdr_v4_bytes) return 0;
        memcpy(&net->hdr, data, hdr_v4_bytes);
        hdr_bytes = hdr_v4_bytes;
    } else if (h->version == 5u) {
        if (size < hdr_v5_bytes) return 0;
        memcpy(&net->hdr, data, hdr_v5_bytes);
        hdr_bytes = hdr_v5_bytes;
    } else if (h->version >= 6u) {
        if (size < hdr_v6_bytes) return 0;
        memcpy(&net->hdr, data, hdr_v6_bytes);
        hdr_bytes = hdr_v6_bytes;
    }
    if (h->version < 6u || h->arch_type != MP_INFER_ARCH_MLP || h->loop_depth == 0u) {
        h->loop_depth = 1u;
    }
    if (h->loop_depth > MP_INFER_MAX_LOOP_DEPTH) return 0;

    if (h->obs_dim == 0u || h->hidden_size == 0u ||
        h->num_layers > MP_INFER_MAX_LAYERS ||
        h->actor_out_dim == 0u || h->actor_out_dim > MP_INFER_MAX_HEAD_DIM) {
        return 0;
    }

    size_t D = h->obs_dim;
    size_t H = h->hidden_size;
    size_t L = h->num_layers;
    size_t O = h->actor_out_dim;
    size_t blk_out = (h->arch_type == MP_INFER_ARCH_MLP) ? H : (3u * H);

    int has_conv = (h->conv_c_in > 0u && h->conv_h_in > 0u && h->conv_w_in > 0u);
    int has_ent  = (!has_conv && h->entity_ego > 0u && h->entity_max > 0u && h->entity_max <= MP_INFER_MAX_ENTITIES &&
                    h->entity_dim >= 2u && h->entity_embed > 0u && h->entity_heads > 0u &&
                    (h->entity_embed % h->entity_heads) == 0u &&
                    h->entity_ego + h->entity_max * h->entity_dim <= h->obs_dim);
    if (has_conv) {
        uint32_t s1 = h->conv_s1 ? h->conv_s1 : 1u;
        uint32_t s2 = h->conv_s2 ? h->conv_s2 : 1u;
        net->conv_h1    = (h->conv_h_in - 1u) / s1 + 1u;
        net->conv_w1    = (h->conv_w_in - 1u) / s1 + 1u;
        net->conv_h2    = (net->conv_h1 - 1u) / s2 + 1u;
        net->conv_w2    = (net->conv_w1 - 1u) / s2 + 1u;
        net->flat_dim   = h->obs_dim - (h->conv_c_in * h->conv_h_in * h->conv_w_in);
        net->enc_in_dim = h->conv_c2 * net->conv_h2 * net->conv_w2 + net->flat_dim;
    } else if (has_ent) {
        net->enc_in_dim = h->entity_ego + 2u * h->entity_embed;
    } else {
        net->enc_in_dim = h->obs_dim;
    }
    size_t E = net->enc_in_dim;

    size_t total_floats = 0;
    if (h->has_obs_rms) total_floats += 2u * D;
    if (has_conv) {
        total_floats += (size_t)h->conv_c1 * h->conv_c_in * 9u + h->conv_c1;
        total_floats += (size_t)h->conv_c2 * h->conv_c1 * 9u + h->conv_c2;
    }
    if (has_ent) {
        size_t Dm = h->entity_embed;
        total_floats += Dm * h->entity_dim + Dm;
        if (h->entity_self_attn) {
            total_floats += (3u * Dm) * Dm + (3u * Dm);
            total_floats += Dm * Dm + Dm;
        }
        total_floats += Dm * h->entity_ego + Dm;
        total_floats += (2u * Dm) * Dm + (2u * Dm);
    }
    size_t R = (h->arch_type == MP_INFER_ARCH_MLP && h->loop_depth > 1u) ? h->loop_depth : 1u;
    total_floats += H * E + H;
    total_floats += L * (blk_out * H + blk_out);
    if (R > 1u) total_floats += L * ((R - 1u) * H + R * H);
    total_floats += O * H + O;
    if (h->action_type == MP_INFER_ACT_CONTINUOUS || h->action_type == MP_INFER_ACT_CONTINUOUS_TANH) total_floats += h->action_branches;
    total_floats += H + 1u;

    if (size < hdr_bytes + total_floats * sizeof(float)) return 0;

    net->blob = (float*)malloc(total_floats * sizeof(float));
    if (!net->blob) return 0;
    memcpy(net->blob, (const uint8_t*)data + hdr_bytes, total_floats * sizeof(float));

    const float* p = net->blob;
    if (h->has_obs_rms) {
        net->rms_mean    = p; p += D;
        net->rms_inv_std = p; p += D;
    }
    if (has_conv) {
        net->W_c1 = p; p += (size_t)h->conv_c1 * h->conv_c_in * 9u;
        net->b_c1 = p; p += h->conv_c1;
        net->W_c2 = p; p += (size_t)h->conv_c2 * h->conv_c1 * 9u;
        net->b_c2 = p; p += h->conv_c2;
    }
    if (has_ent) {
        size_t Dm = h->entity_embed;
        net->W_ent = p; p += Dm * h->entity_dim;
        net->b_ent = p; p += Dm;
        if (h->entity_self_attn) {
            net->W_sa_qkv = p; p += (3u * Dm) * Dm;
            net->b_sa_qkv = p; p += (3u * Dm);
            net->W_sa_out = p; p += Dm * Dm;
            net->b_sa_out = p; p += Dm;
        }
        net->W_q   = p; p += Dm * h->entity_ego;
        net->b_q   = p; p += Dm;
        net->W_kv  = p; p += (2u * Dm) * Dm;
        net->b_kv  = p; p += (2u * Dm);
    }
    net->W_enc = p; p += H * E;
    net->b_enc = p; p += H;
    for (size_t l = 0; l < L; ++l) {
        net->W_blk[l] = p; p += blk_out * H;
        net->b_blk[l] = p; p += blk_out;
        if (R > 1u) {
            net->b_loop[l] = p; p += (R - 1u) * H;
            net->g_loop[l] = p; p += R * H;
        }
    }
    net->W_actor = p; p += O * H;
    net->b_actor = p; p += O;
    if (h->action_type == MP_INFER_ACT_CONTINUOUS || h->action_type == MP_INFER_ACT_CONTINUOUS_TANH) {
        net->log_std = p; p += h->action_branches;
    }
    net->W_critic = p; p += H;
    net->b_critic = p;
    return 1;
}

static inline int mp_infer_load_mpw(const char* path, MPInferNet* net) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz <= 0) {
        fclose(f);
        return 0;
    }
    void* raw = malloc((size_t)fsz);
    if (!raw) {
        fclose(f);
        return 0;
    }
    int ok = (fread(raw, 1, (size_t)fsz, f) == (size_t)fsz) &&
             mp_infer_load_mpw_mem(raw, (size_t)fsz, net);
    free(raw);
    fclose(f);
    return ok;
}

static inline int mp_infer_state_init(const MPInferNet* net, MPInferState* st, uint64_t seed) {
    memset(st, 0, sizeof(*st));
    size_t L = net->hdr.num_layers;
    size_t H = net->hdr.hidden_size;
    size_t D = net->hdr.obs_dim;
    size_t c_scratch = 0u;
    if (net->hdr.conv_c_in > 0u) {
        c_scratch = (size_t)net->hdr.conv_c1 * net->conv_h1 * net->conv_w1 +
                    (size_t)net->hdr.conv_c2 * net->conv_h2 * net->conv_w2 +
                    (size_t)net->enc_in_dim;
    } else if (net->W_ent != NULL) {
        size_t K  = net->hdr.entity_max;
        size_t Dm = net->hdr.entity_embed;
        c_scratch = Dm + K * Dm + K * 2u * Dm + (size_t)net->enc_in_dim;
        if (net->W_sa_qkv != NULL) c_scratch += K * 3u * Dm + K * Dm + Dm;
    }
    size_t h_elems = (L > 0 ? L * H : 1u);
    st->h = (float*)calloc(h_elems, sizeof(float));
    st->buf = (float*)calloc(D + c_scratch + 5u * H, sizeof(float));
    if (!st->h || !st->buf) {
        free(st->h);
        free(st->buf);
        st->h = NULL;
        st->buf = NULL;
        return 0;
    }
    st->rng_state = seed ^ 0x853C49E6748FEA9BULL;
    st->rng_inc   = 0xDA3E39CB94B95BDBULL;
    (void)mp_infer_pcg_next(st);
    return 1;
}

static inline void mp_infer_state_reset(const MPInferNet* net, MPInferState* st) {
    if (st && st->h && net->hdr.num_layers > 0) {
        memset(st->h, 0, (size_t)net->hdr.num_layers * net->hdr.hidden_size * sizeof(float));
    }
}

static inline void mp_infer_state_free(MPInferState* st) {
    if (st) {
        free(st->h);
        free(st->buf);
        memset(st, 0, sizeof(*st));
    }
}

static inline void mp_infer_decode_action(
    const MPInferNet* net,
    MPInferState*     st,
    const uint8_t*    action_mask,
    int               deterministic,
    MPInferOut*       out
) {
    if (net->hdr.action_type == MP_INFER_ACT_CONTINUOUS || net->hdr.action_type == MP_INFER_ACT_CONTINUOUS_TANH) {
        uint32_t K = net->hdr.action_branches;
        int squashed = (net->hdr.action_type == MP_INFER_ACT_CONTINUOUS_TANH);
        for (uint32_t d = 0; d < K; ++d) {
            float pre_a = out->head_out[d];
            if (!deterministic && st) {
                float u1 = mp_infer_uniform(st);
                if (u1 < 1e-7f) u1 = 1e-7f;
                float u2 = mp_infer_uniform(st);
                float z = sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
                float ls = mp_infer_clamp(net->log_std[d], -4.0f, 1.5f);
                pre_a += expf(ls) * z;
            }
            out->actions_f32[d] = squashed ? tanhf(mp_infer_clamp(pre_a, -5.0f, 5.0f)) : pre_a;
        }
        return;
    }

    uint32_t K = net->hdr.action_branches;
    uint32_t off = 0u;
    for (uint32_t br = 0; br < K; ++br) {
        uint32_t bs = net->hdr.branch_sizes[br];
        int any_legal = 0;
        if (action_mask) {
            for (uint32_t a = 0; a < bs; ++a) {
                if (action_mask[off + a] != 0u) { any_legal = 1; break; }
            }
        }
        int apply_mask = (action_mask != NULL) && any_legal;

        float max_l = -1e30f;
        uint32_t best = 0u;
        for (uint32_t a = 0; a < bs; ++a) {
            if (apply_mask && action_mask[off + a] == 0u) continue;
            if (out->head_out[off + a] > max_l) {
                max_l = out->head_out[off + a];
                best = a;
            }
        }
        if (deterministic || !st) {
            out->actions_i32[br] = (int32_t)best;
        } else {
            float sum_e = 0.0f;
            float probs[MP_INFER_MAX_HEAD_DIM];
            for (uint32_t a = 0; a < bs; ++a) {
                int legal = !apply_mask || (action_mask[off + a] != 0u);
                probs[a] = legal ? expf(out->head_out[off + a] - max_l) : 0.0f;
                sum_e += probs[a];
            }
            float u = mp_infer_uniform(st) * sum_e;
            float cdf = 0.0f;
            uint32_t chosen = best;
            for (uint32_t a = 0; a < bs; ++a) {
                if (probs[a] <= 0.0f) continue;
                cdf += probs[a];
                if (u < cdf) { chosen = a; break; }
            }
            out->actions_i32[br] = (int32_t)chosen;
        }
        off += bs;
    }
}

static inline void mp_infer_norm_obs(const MPInferNet* net, const float* obs, float* dst) {
    const uint32_t D = net->hdr.obs_dim;
    if (!net->hdr.has_obs_rms) {
        memcpy(dst, obs, D * sizeof(float));
        return;
    }
    uint32_t d = 0u;
#if defined(MP_INFER_SIMD_NEON)
    float32x4_t lo = vdupq_n_f32(-10.0f);
    float32x4_t hi = vdupq_n_f32(10.0f);
    for (; d + 4u <= D; d += 4u) {
        float32x4_t v = vmulq_f32(vsubq_f32(vld1q_f32(obs + d), vld1q_f32(net->rms_mean + d)),
                                  vld1q_f32(net->rms_inv_std + d));
        vst1q_f32(dst + d, vminq_f32(vmaxq_f32(v, lo), hi));
    }
#endif
    for (; d < D; ++d) {
        dst[d] = mp_infer_clamp((obs[d] - net->rms_mean[d]) * net->rms_inv_std[d], -10.0f, 10.0f);
    }
}

static inline void mp_infer_step_masked(
    const MPInferNet* net,
    MPInferState*     st,
    const float*      obs,
    const uint8_t*    action_mask, // NULL or [actor_out_dim] (1=legal, 0=illegal)
    int               done,
    int               deterministic,
    MPInferOut*       out
) {
    const uint32_t D = net->hdr.obs_dim;
    const uint32_t E = net->enc_in_dim;
    const uint32_t H = net->hdr.hidden_size;
    const uint32_t L = net->hdr.num_layers;
    const uint32_t O = net->hdr.actor_out_dim;

    float* ptr   = st->buf;
    float* x_obs = ptr; ptr += D;
    const float* enc_vec = obs;
    if (net->hdr.has_obs_rms || net->hdr.conv_c_in > 0u || net->W_ent != NULL) {
        mp_infer_norm_obs(net, obs, x_obs);
        enc_vec = x_obs;
    }

    if (net->hdr.conv_c_in > 0u) {
        size_t c1_sz = (size_t)net->hdr.conv_c1 * net->conv_h1 * net->conv_w1;
        size_t c2_sz = (size_t)net->hdr.conv_c2 * net->conv_h2 * net->conv_w2;
        float* c1_out = ptr; ptr += c1_sz;
        float* c2_out = ptr; ptr += c2_sz;
        float* enc_in = ptr; ptr += E;

        mp_infer_conv2d_3x3_silu(x_obs, net->W_c1, net->b_c1, c1_out,
                                 net->hdr.conv_c_in, net->hdr.conv_h_in, net->hdr.conv_w_in,
                                 net->hdr.conv_c1, net->conv_h1, net->conv_w1, net->hdr.conv_s1);
        mp_infer_conv2d_3x3_silu(c1_out, net->W_c2, net->b_c2, c2_out,
                                 net->hdr.conv_c1, net->conv_h1, net->conv_w1,
                                 net->hdr.conv_c2, net->conv_h2, net->conv_w2, net->hdr.conv_s2);
        memcpy(enc_in, c2_out, c2_sz * sizeof(float));
        if (net->flat_dim > 0u) {
            uint32_t flat_off = net->hdr.conv_c_in * net->hdr.conv_h_in * net->hdr.conv_w_in;
            memcpy(enc_in + c2_sz, x_obs + flat_off, net->flat_dim * sizeof(float));
        }
        enc_vec = enc_in;
    } else if (net->W_ent != NULL) {
        size_t K  = net->hdr.entity_max;
        size_t Dm = net->hdr.entity_embed;
        float* q_buf  = ptr; ptr += Dm;
        float* ent_h  = ptr; ptr += K * Dm;
        float* kv_buf = ptr; ptr += K * 2u * Dm;
        float* sa_qkv = NULL;
        float* sa_ctx = NULL;
        float* sa_tmp = NULL;
        if (net->W_sa_qkv != NULL) {
            sa_qkv = ptr; ptr += K * 3u * Dm;
            sa_ctx = ptr; ptr += K * Dm;
            sa_tmp = ptr; ptr += Dm;
        }
        float* enc_in = ptr; ptr += E;
        mp_infer_entity_mha(net, x_obs, q_buf, ent_h, kv_buf, sa_qkv, sa_ctx, sa_tmp, enc_in);
        enc_vec = enc_in;
    }

    float* x_a  = ptr; ptr += H;
    float* x_b  = ptr; ptr += H;
    float* proj = ptr;

    // 1. Encoder: SiLU(W_enc @ enc_vec + b_enc)
    mp_infer_matvec(net->W_enc, net->b_enc, enc_vec, x_a, H, E, 1);

    // 2. Stacked blocks (MLP SiLU or MinGRU + Highway)
    float* x_in  = x_a;
    float* x_out = x_b;
    if (net->hdr.arch_type == MP_INFER_ARCH_MLP) {
        const uint32_t R = (net->hdr.loop_depth > 1u) ? net->hdr.loop_depth : 1u;
        if (R == 1u) {
            for (uint32_t l = 0u; l < L; ++l) {
                mp_infer_matvec(net->W_blk[l], net->b_blk[l], x_in, x_out, H, H, 1);
                float* tmp = x_in; x_in = x_out; x_out = tmp;
            }
        } else {
            for (uint32_t l = 0u; l < L; ++l) {
                for (uint32_t r = 0u; r < R; ++r) {
                    const float* br = (r == 0u) ? net->b_blk[l] : (net->b_loop[l] + (size_t)(r - 1u) * H);
                    const float* gr = net->g_loop[l] + (size_t)r * H;
                    mp_infer_matvec(net->W_blk[l], br, x_in, proj, H, H, 1);
                    for (uint32_t c = 0u; c < H; ++c) x_out[c] = x_in[c] + gr[c] * proj[c];
                    float* tmp = x_in; x_in = x_out; x_out = tmp;
                }
            }
        }
    } else {
        const uint32_t threeH = 3u * H;
        for (uint32_t l = 0u; l < L; ++l) {
            mp_infer_matvec(net->W_blk[l], net->b_blk[l], x_in, proj, threeH, H, 0);
            mp_infer_mingru_hw_step(proj, x_in, st->h + (size_t)l * H, x_out, H, done);
            float* tmp = x_in; x_in = x_out; x_out = tmp;
        }
    }

    // 3. Actor & Critic Heads
    mp_infer_matvec(net->W_actor, net->b_actor, x_in, out->head_out, O, H, 0);
    float val = net->b_critic[0] + mp_infer_dot(net->W_critic, x_in, H);
    out->value = net->hdr.use_symlog ? mp_infer_symexp(val) : val;

    // 4. Decode action
    mp_infer_decode_action(net, st, action_mask, deterministic, out);
}

static inline void mp_infer_step(
    const MPInferNet* net,
    MPInferState*     st,
    const float*      obs,
    int               done,
    int               deterministic,
    MPInferOut*       out
) {
    mp_infer_step_masked(net, st, obs, NULL, done, deterministic, out);
}

// ============================================================================
// High-Throughput Batched Inference (4x4 Register-Blocked NEON SGEMM!)
// Steps B agents with 4x weight reuse in registers -> 25x-50x+ faster than scalar!
// ============================================================================
static inline void mp_infer_step_batch(
    const MPInferNet* net,
    MPInferState*     states,      // [B] (may be NULL if arch == MLP && deterministic)
    const float*      obs_batch,   // [B, obs_dim]
    const uint8_t*    masks_batch, // NULL or [B, actor_out_dim]
    const uint8_t*    dones_batch, // NULL or [B]
    uint32_t          B,
    int               deterministic,
    MPInferOut*       outs_batch   // [B]
) {
    const uint32_t D = net->hdr.obs_dim;
    const uint32_t H = net->hdr.hidden_size;
    const uint32_t L = net->hdr.num_layers;
    const uint32_t O = net->hdr.actor_out_dim;
    uint32_t bi = 0u;

#if defined(MP_INFER_SIMD_NEON)
    if (net->hdr.conv_c_in == 0u && net->W_ent == NULL && D <= 512u && H <= 512u &&
        (net->hdr.arch_type == MP_INFER_ARCH_MLP || states != NULL)) {
        float obs_t[4u * 512u];
        float xa[4u * 512u];
        float xb[4u * 512u];
        float proj[4u * 1536u];
        float heads[4u * MP_INFER_MAX_HEAD_DIM];
        const int is_mlp = (net->hdr.arch_type == MP_INFER_ARCH_MLP);
        const uint32_t threeH = 3u * H;

        for (; bi + 4u <= B; bi += 4u) {
            const float* enc_src = obs_batch + (size_t)bi * D;
            uint32_t enc_stride = D;
            if (net->hdr.has_obs_rms) {
                for (uint32_t r = 0u; r < 4u; ++r) {
                    mp_infer_norm_obs(net, obs_batch + (size_t)(bi + r) * D, obs_t + (size_t)r * D);
                }
                enc_src = obs_t;
            }

            // 1. Encoder (4 agents x 4 weight rows in NEON registers!)
            mp_infer_gemm4_neon(net->W_enc, net->b_enc, enc_src, enc_stride, xa, H, H, D, 1);

            // 2. Stacked Blocks
            float* cur_in  = xa;
            float* cur_out = xb;
            if (is_mlp) {
                const uint32_t R = (net->hdr.loop_depth > 1u) ? net->hdr.loop_depth : 1u;
                if (R == 1u) {
                    for (uint32_t l = 0u; l < L; ++l) {
                        mp_infer_gemm4_neon(net->W_blk[l], net->b_blk[l], cur_in, H, cur_out, H, H, H, 1);
                        float* tmp = cur_in; cur_in = cur_out; cur_out = tmp;
                    }
                } else {
                    for (uint32_t l = 0u; l < L; ++l) {
                        for (uint32_t r = 0u; r < R; ++r) {
                            const float* br = (r == 0u) ? net->b_blk[l] : (net->b_loop[l] + (size_t)(r - 1u) * H);
                            const float* gr = net->g_loop[l] + (size_t)r * H;
                            mp_infer_gemm4_neon(net->W_blk[l], br, cur_in, H, proj, H, H, H, 1);
                            for (uint32_t a = 0u; a < 4u; ++a) {
                                const float* xin = cur_in  + (size_t)a * H;
                                const float* sil = proj    + (size_t)a * H;
                                float*       xou = cur_out + (size_t)a * H;
                                uint32_t c = 0u;
                                for (; c + 4u <= H; c += 4u)
                                    vst1q_f32(xou + c, vfmaq_f32(vld1q_f32(xin + c), vld1q_f32(gr + c), vld1q_f32(sil + c)));
                                for (; c < H; ++c) xou[c] = xin[c] + gr[c] * sil[c];
                            }
                            float* tmp = cur_in; cur_in = cur_out; cur_out = tmp;
                        }
                    }
                }
            } else {
                for (uint32_t l = 0u; l < L; ++l) {
                    mp_infer_gemm4_neon(net->W_blk[l], net->b_blk[l], cur_in, H, proj, threeH, threeH, H, 0);
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        int dn = dones_batch ? (dones_batch[bi + r] != 0u) : 0;
                        mp_infer_mingru_hw_step(proj + (size_t)r * threeH, cur_in + (size_t)r * H,
                                                states[bi + r].h + (size_t)l * H, cur_out + (size_t)r * H, H, dn);
                    }
                    float* tmp = cur_in; cur_in = cur_out; cur_out = tmp;
                }
            }

            // 3. Actor & Critic Heads
            mp_infer_gemm4_neon(net->W_actor, net->b_actor, cur_in, H, heads, O, O, H, 0);
            for (uint32_t r = 0u; r < 4u; ++r) {
                MPInferOut* o = &outs_batch[bi + r];
                memcpy(o->head_out, heads + (size_t)r * O, O * sizeof(float));
                float val = net->b_critic[0] + mp_infer_dot(net->W_critic, cur_in + (size_t)r * H, H);
                o->value = net->hdr.use_symlog ? mp_infer_symexp(val) : val;
                const uint8_t* msk = masks_batch ? (masks_batch + (size_t)(bi + r) * O) : NULL;
                mp_infer_decode_action(net, states ? &states[bi + r] : NULL, msk, deterministic, o);
            }
        }
    }
#endif

    // Remainder (or Conv2D / large H fallback)
    for (; bi < B; ++bi) {
        int dn = dones_batch ? (dones_batch[bi] != 0u) : 0;
        const uint8_t* msk = masks_batch ? (masks_batch + (size_t)bi * O) : NULL;
        mp_infer_step_masked(net, &states[bi], obs_batch + (size_t)bi * D, msk, dn, deterministic, &outs_batch[bi]);
    }
}

#ifdef __cplusplus
}
#endif

#endif // METALPUFFER_RUNTIME_PUFFERNET_H
