// The learner of the short Breakout recipe on the CPU: matrix products on the CPU's matrix unit (through Accelerate),
// the rest in NEON. It follows the Metal trainer: PPO with fresh returns in every update, then Muon and AdamW.
// The values for the returns come from the same forward pass as the loss, because both use the same weights.
#pragma once
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace learner {
#ifndef MP_INPUTS
#define MP_INPUTS 8 // how many of the game's 118 observations the network reads, from the front
#endif
#ifndef MP_HIDDEN
#define MP_HIDDEN 24
#endif
constexpr int kIn = MP_INPUTS, kStride = (kIn + 3) / 4 * 4, kHid = MP_HIDDEN, kAct = 3, kOut = kAct + 1, kSteps = 32;
static_assert(kIn >= 4 && kIn <= 118 && kHid % 4 == 0);
constexpr int kEnvs = 8, kRows = kEnvs * kSteps; // one block: 8 games for 32 steps, ordered [step][game]
#ifndef MP_BLOCKS
#define MP_BLOCKS 16 // 16 blocks = 128 games = 4,096 samples an update
#endif
constexpr int kChunks = MP_BLOCKS, kUpdates = 4;
#ifndef MP_GAMMA
#define MP_GAMMA .99f
#endif
#ifndef MP_ENTROPY
#define MP_ENTROPY .00489364704f
#endif
constexpr float kGamma = MP_GAMMA, kLambda = .982877254f, kClip = .81228894f, kValueCoef = .5f, kEntropy = MP_ENTROPY,
                kMaxNorm = 1.10759413f, kValueClip = 4.97819614f, kMomentum = .869982362f, kMuonRate = .0627130643f,
                kAdamRate = .1f, kInputL1 = .007f;
constexpr int kPairA = 0, kPairB = 2; // the two inputs Muon sees as sum and difference
constexpr float kHalfRoot = .7071067811865475f;
inline float input_gain(int i) { constexpr float g[10] = {.25f, 1, 96, 4, 192, 96, 1, 1, .003f, .003f}; return i < 10 ? g[i] : .003f; }
inline float start_scale(int i) { constexpr float g[10] = {.25f, 1, 1, .25f, 1, 1, .25f, .25f, .001f, .001f}; return i < 10 ? g[i] : .001f; }

struct alignas(64) Net { // weights are [input][output]; a gradient has the same layout
    float we[kIn * kHid], be[kHid], wb[kHid * kHid], bb[kHid], wh[kHid * kOut], bh[kOut];
};
constexpr int kParams = kIn * kHid + kHid + kHid * kHid + kHid + kHid * kOut + kOut;

struct Samples {
    const float *x, *old_logp, *old_value, *reward, *done; // done: the game ended in this step
    const int32_t *action;
};
struct Stats { // sums over samples, for the training log
    float policy, value, entropy, kl, clipped;
};

inline float32x4_t exp4(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87)), vdupq_n_f32(88));
    const float32x4_t t = vmulq_n_f32(x, 1.44269504088896341f), n = vrndnq_f32(t), f = vsubq_f32(t, n);
    float32x4_t p = vdupq_n_f32(1.5403530393381606e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3333558146428443e-3f), p, f);
    p = vfmaq_f32(vdupq_n_f32(9.618129107628477e-3f), p, f);
    p = vfmaq_f32(vdupq_n_f32(5.550410866482158e-2f), p, f);
    p = vfmaq_f32(vdupq_n_f32(2.402265069591007e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(6.931471805599453e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.f), p, f);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}
inline float32x4_t log4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1);
    const int32x4_t bits = vreinterpretq_s32_f32(x);
    int32x4_t e = vsubq_s32(vshrq_n_s32(bits, 23), vdupq_n_s32(127));
    float32x4_t m = vreinterpretq_f32_s32(vorrq_s32(vandq_s32(bits, vdupq_n_s32(0x7fffff)), vdupq_n_s32(0x3f800000)));
    const uint32x4_t big = vcgeq_f32(m, vdupq_n_f32(1.41421356f));
    m = vbslq_f32(big, vmulq_n_f32(m, .5f), m), e = vsubq_s32(e, vreinterpretq_s32_u32(big));
    const float32x4_t s = vdivq_f32(vsubq_f32(m, one), vaddq_f32(m, one)), s2 = vmulq_f32(s, s);
    float32x4_t p = vdupq_n_f32(1.f / 9);
    p = vfmaq_f32(vdupq_n_f32(1.f / 7), p, s2);
    p = vfmaq_f32(vdupq_n_f32(1.f / 5), p, s2);
    p = vfmaq_f32(vdupq_n_f32(1.f / 3), p, s2);
    p = vfmaq_f32(one, p, s2);
    return vfmaq_f32(vmulq_f32(vaddq_f32(s, s), p), vcvtq_f32_s32(e), vdupq_n_f32(.693147180559945f));
}
inline float32x4_t silu4(float32x4_t x, float32x4_t *slope = nullptr) {
    const float32x4_t one = vdupq_n_f32(1), e = exp4(vnegq_f32(x)), s = vdivq_f32(one, vaddq_f32(one, e));
    if (slope)
        *slope = vmulq_f32(s, vfmaq_f32(one, x, vmulq_f32(e, s)));
    return vmulq_f32(x, s);
}

struct alignas(128) Scratch {
    float h0[kRows * kHid], d0[kRows * kHid], h1[kRows * kHid], d1[kRows * kHid], y[kRows * kOut];
    float dy[kRows * kOut], g1[kRows * kHid], g0[kRows * kHid], adv[kRows], ret[kRows];
};

inline void gemm(bool ta, bool tb, int m, int n, int k, const float *a, int lda, const float *b, int ldb, float beta, float *c, int ldc) {
    cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, m, n, k, 1, a, lda, b, ldb, beta, c, ldc);
}
inline void silu_rows(float *h, float *d, const float *bias) {
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kHid; c += 4) {
            float32x4_t slope;
            vst1q_f32(h + r * kHid + c, silu4(vaddq_f32(vld1q_f32(h + r * kHid + c), vld1q_f32(bias + c)), &slope));
            vst1q_f32(d + r * kHid + c, slope);
        }
}
inline void times_and_sum(float *g, const float *d, float *sum) {
    float32x4_t acc[kHid / 4];
    for (int c = 0; c < kHid; c += 4)
        acc[c / 4] = vld1q_f32(sum + c);
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kHid; c += 4) {
            const float32x4_t v = vmulq_f32(vld1q_f32(g + r * kHid + c), vld1q_f32(d + r * kHid + c));
            vst1q_f32(g + r * kHid + c, v), acc[c / 4] = vaddq_f32(acc[c / 4], v);
        }
    for (int c = 0; c < kHid; c += 4)
        vst1q_f32(sum + c, acc[c / 4]);
}
inline void returns(const Samples &b, Scratch &s) {
    for (int e = 0; e < kEnvs; ++e) {
        const int last = (kSteps - 1) * kEnvs + e; // as PufferLib: the last step gets no advantage and keeps its own value
        float next = s.y[last * kOut + kAct], a = 0;
        s.adv[last] = 0, s.ret[last] = next;
        for (int t = kSteps - 2; t >= 0; --t) {
            const int r = t * kEnvs + e;
            const float v = s.y[r * kOut + kAct], alive = 1 - b.done[r], reward = std::clamp(b.reward[r], -1.f, 1.f);
            a = reward + kGamma * alive * next - v + kGamma * kLambda * alive * a;
            s.adv[r] = a, s.ret[r] = a + v, next = v;
        }
    }
}
inline void loss(const Samples &b, Scratch &s, Net &grad, Stats &stats) {
    const float32x4_t one = vdupq_n_f32(1), zero = vdupq_n_f32(0), lo = vdupq_n_f32(1 - kClip), hi = vdupq_n_f32(1 + kClip);
    const float32x4_t reach = vdupq_n_f32(kValueClip);
    float32x4_t bias[kOut] = {zero, zero, zero, zero};
    float32x4_t policy_sum = zero, value_sum = zero, entropy_sum = zero, kl_sum = zero, clipped_sum = zero;
    for (int r = 0; r < kRows; r += 4) {
        const float32x4x4_t y = vld4q_f32(s.y + r * kOut);
        const float32x4_t top = vmaxq_f32(y.val[0], vmaxq_f32(y.val[1], y.val[2]));
        const int32x4_t chosen = vld1q_s32(b.action + r);
        float32x4_t p[kAct], logp[kAct], total = zero, entropy = zero, picked = zero;
        uint32x4_t is[kAct];
        for (int a = 0; a < kAct; ++a)
            logp[a] = vsubq_f32(y.val[a], top), p[a] = exp4(logp[a]), total = vaddq_f32(total, p[a]);
        const float32x4_t inv = vdivq_f32(one, total), log_total = log4(total);
        for (int a = 0; a < kAct; ++a) {
            p[a] = vmulq_f32(p[a], inv), logp[a] = vsubq_f32(logp[a], log_total), is[a] = vceqq_s32(chosen, vdupq_n_s32(a));
            entropy = vfmsq_f32(entropy, p[a], logp[a]), picked = vbslq_f32(is[a], logp[a], picked);
        }
        const float32x4_t log_ratio = vsubq_f32(picked, vld1q_f32(b.old_logp + r)), ratio = exp4(log_ratio), change = vsubq_f32(ratio, one);
        const float32x4_t adv = vld1q_f32(s.adv + r), plain = vmulq_f32(adv, ratio);
        const float32x4_t clipped = vmulq_f32(adv, vminq_f32(vmaxq_f32(ratio, lo), hi));
        const float32x4_t g = vbslq_f32(vcleq_f32(plain, clipped), vnegq_f32(plain), zero); // d loss / d log-probability
        float32x4x4_t d;
        for (int a = 0; a < kAct; ++a) {
            const float32x4_t pick = vbslq_f32(is[a], one, zero);
            d.val[a] = vfmaq_f32(vmulq_f32(g, vsubq_f32(pick, p[a])), vmulq_n_f32(p[a], kEntropy), vaddq_f32(logp[a], entropy));
        }
        const float32x4_t v = y.val[kAct], old = vld1q_f32(b.old_value + r), ret = vld1q_f32(s.ret + r);
        const float32x4_t step = vsubq_f32(v, old), diff = vsubq_f32(v, ret);
        const float32x4_t capped = vsubq_f32(vaddq_f32(old, vminq_f32(vmaxq_f32(step, vnegq_f32(reach)), reach)), ret);
        const uint32x4_t flat = vandq_u32(vcgtq_f32(vabsq_f32(step), reach), vcgtq_f32(vmulq_f32(capped, capped), vmulq_f32(diff, diff)));
        d.val[kAct] = vbslq_f32(flat, zero, vmulq_n_f32(diff, kValueCoef));
        vst4q_f32(s.dy + r * kOut, d);
        policy_sum = vsubq_f32(policy_sum, vminq_f32(plain, clipped)), entropy_sum = vaddq_f32(entropy_sum, entropy);
        value_sum = vaddq_f32(value_sum, vbslq_f32(flat, vmulq_f32(capped, capped), vmulq_f32(diff, diff)));
        kl_sum = vaddq_f32(kl_sum, vsubq_f32(change, log_ratio));
        clipped_sum = vaddq_f32(clipped_sum, vbslq_f32(vcagtq_f32(change, vdupq_n_f32(kClip)), one, zero));
        for (int o = 0; o < kOut; ++o)
            bias[o] = vaddq_f32(bias[o], d.val[o]);
    }
    for (int o = 0; o < kOut; ++o)
        grad.bh[o] += vaddvq_f32(bias[o]);
    stats.policy += vaddvq_f32(policy_sum), stats.value += .5f * vaddvq_f32(value_sum), stats.entropy += vaddvq_f32(entropy_sum);
    stats.kl += vaddvq_f32(kl_sum), stats.clipped += vaddvq_f32(clipped_sum);
}

// The output layer is four numbers wide. Accelerate is slow at that width, so its three products are written out.
inline void outputs(const float *h, const Net &n, float *y) {
    const float32x4_t bias = vld1q_f32(n.bh);
    for (int r = 0; r < kRows; r += 8) {
        float32x4_t a[8];
        for (auto &v : a) v = bias;
        for (int j = 0; j < kHid; ++j) {
            const float32x4_t w = vld1q_f32(n.wh + j * kOut);
            for (int k = 0; k < 8; ++k) a[k] = vfmaq_n_f32(a[k], w, h[(r + k) * kHid + j]);
        }
        for (int k = 0; k < 8; ++k) vst1q_f32(y + (r + k) * kOut, a[k]);
    }
}
inline void output_gradient(const float *h, const float *dy, float *grad) {
    for (int j = 0; j < kHid; j += 8) {
        float32x4_t a[8];
        for (int k = 0; k < 8; ++k) a[k] = vld1q_f32(grad + (j + k) * kOut);
        for (int r = 0; r < kRows; ++r) {
            const float32x4_t d = vld1q_f32(dy + r * kOut), lo = vld1q_f32(h + r * kHid + j), hi = vld1q_f32(h + r * kHid + j + 4);
            a[0] = vfmaq_laneq_f32(a[0], d, lo, 0), a[1] = vfmaq_laneq_f32(a[1], d, lo, 1), a[2] = vfmaq_laneq_f32(a[2], d, lo, 2), a[3] = vfmaq_laneq_f32(a[3], d, lo, 3);
            a[4] = vfmaq_laneq_f32(a[4], d, hi, 0), a[5] = vfmaq_laneq_f32(a[5], d, hi, 1), a[6] = vfmaq_laneq_f32(a[6], d, hi, 2), a[7] = vfmaq_laneq_f32(a[7], d, hi, 3);
        }
        for (int k = 0; k < 8; ++k) vst1q_f32(grad + (j + k) * kOut, a[k]);
    }
}
// Back through the output layer, times the activation's slope; adds the column sums to `sum`.
inline void outputs_back(const float *dy, const Net &n, const float *slope, float *g, float *sum) {
    float w[kOut * kHid];
    for (int j = 0; j < kHid; ++j)
        for (int o = 0; o < kOut; ++o) w[o * kHid + j] = n.wh[j * kOut + o];
    float32x4_t total[kHid / 4];
    for (int c = 0; c < kHid; c += 4) total[c / 4] = vld1q_f32(sum + c);
    for (int r = 0; r < kRows; ++r) {
        const float32x4_t d = vld1q_f32(dy + r * kOut);
        for (int c = 0; c < kHid; c += 4) {
            float32x4_t v = vmulq_laneq_f32(vld1q_f32(w + c), d, 0);
            v = vfmaq_laneq_f32(v, vld1q_f32(w + kHid + c), d, 1), v = vfmaq_laneq_f32(v, vld1q_f32(w + 2 * kHid + c), d, 2);
            v = vmulq_f32(vfmaq_laneq_f32(v, vld1q_f32(w + 3 * kHid + c), d, 3), vld1q_f32(slope + r * kHid + c));
            vst1q_f32(g + r * kHid + c, v), total[c / 4] = vaddq_f32(total[c / 4], v);
        }
    }
    for (int c = 0; c < kHid; c += 4) vst1q_f32(sum + c, total[c / 4]);
}

// Adds one block's summed gradient to `grad` and its sums for the log to `stats`.
inline void gradient(const Samples &b, const Net &n, Scratch &s, Net &grad, Stats &stats) {
    gemm(false, false, kRows, kHid, kIn, b.x, kStride, n.we, kHid, 0, s.h0, kHid), silu_rows(s.h0, s.d0, n.be);
    gemm(false, false, kRows, kHid, kHid, s.h0, kHid, n.wb, kHid, 0, s.h1, kHid), silu_rows(s.h1, s.d1, n.bb);
    outputs(s.h1, n, s.y), returns(b, s), loss(b, s, grad, stats);
    output_gradient(s.h1, s.dy, grad.wh), outputs_back(s.dy, n, s.d1, s.g1, grad.bb);
    float turned[kHid * kHid]; // Accelerate is twice as slow when the right side is transposed for it
    vDSP_mtrans(n.wb, 1, turned, 1, kHid, kHid);
    gemm(true, false, kHid, kHid, kRows, s.h0, kHid, s.g1, kHid, 1, grad.wb, kHid);
    gemm(false, false, kRows, kHid, kHid, s.g1, kHid, turned, kHid, 0, s.g0, kHid), times_and_sum(s.g0, s.d0, grad.be);
    gemm(true, false, kIn, kHid, kRows, b.x, kStride, s.g0, kHid, 1, grad.we, kHid);
}

// Five Newton-Schulz steps on x [rows, columns], through its smaller side, with the Metal kernel's coefficients.
inline void orthogonalise(float *x, int rows, int columns) {
    constexpr float c[5][3] = {{4.0848f, -6.8946f, 2.9270f}, {3.9505f, -6.3029f, 2.6377f}, {3.7418f, -5.5913f, 2.3037f},
                               {2.8769f, -3.1427f, 1.2046f}, {2.8366f, -3.0525f, 1.2012f}};
    const bool wide = rows < columns;
    const int n = wide ? rows : columns, size = rows * columns;
    float gram[kHid * kHid], poly[kHid * kHid], other[std::max(kIn, kHid) * kHid], norm = 0;
    vDSP_svesq(x, 1, &norm, vDSP_Length(size));
    const float scale = 1 / std::max(std::sqrt(norm), 1e-7f);
    vDSP_vsmul(x, 1, &scale, x, 1, vDSP_Length(size));
    float *from = x, *to = other;
    for (const auto &k : c) {
        if (wide) gemm(false, true, n, n, columns, from, columns, from, columns, 0, gram, n);
        else gemm(true, false, n, n, rows, from, n, from, n, 0, gram, n);
        gemm(false, false, n, n, n, gram, n, gram, n, 0, poly, n);
        for (int i = 0; i < n * n; ++i)
            poly[i] = k[2] * poly[i] + k[1] * gram[i] + (i % (n + 1) ? 0 : k[0]);
        if (wide) gemm(false, false, rows, columns, n, poly, n, from, columns, 0, to, columns);
        else gemm(false, false, rows, n, n, from, n, poly, n, 0, to, n);
        std::swap(from, to);
    }
    if (from != x)
        std::memcpy(x, from, sizeof(float) * size);
}

struct Optimizer {
    Net momentum{}, square{}; // biases use the same slots for AdamW's two averages
    int steps = 0;
    static void mix_pair(Net &u) {
        float *a = u.we + kPairA * kHid, *b = u.we + kPairB * kHid;
        for (int j = 0; j < kHid; ++j) {
            const float p = a[j], q = b[j];
            a[j] = (p + q) * kHalfRoot, b[j] = (p - q) * kHalfRoot;
        }
    }
    // `sum` holds the summed gradient of `samples` samples and is overwritten. Returns the gradient's length before clipping.
    float step(Net &net, Net &sum, int samples, float schedule) {
        ++steps;
        const float mean = 1.f / samples;
        float norm = 0;
        vDSP_svesq(sum.we, 1, &norm, kParams), norm = std::sqrt(norm) * mean;
        const float k = mean * (norm > kMaxNorm ? kMaxNorm / (norm + 1e-6f) : 1);
        const float rate = kAdamRate * schedule, c1 = float(1 / (1 - std::pow(.9, steps))), c2 = float(1 / (1 - std::pow(.999, steps)));
        const struct { float *w, *g, *m, *v; int n; } biases[] = {{net.be, sum.be, momentum.be, square.be, kHid},
            {net.bb, sum.bb, momentum.bb, square.bb, kHid}, {net.bh, sum.bh, momentum.bh, square.bh, kOut}};
        for (const auto &b : biases)
            for (int i = 0; i < b.n; ++i) {
                const float g = b.g[i] * k;
                b.m[i] = .9f * b.m[i] + .1f * g, b.v[i] = .999f * b.v[i] + .001f * g * g;
                b.w[i] -= rate * (b.m[i] * c1) / (std::sqrt(b.v[i] * c2) + 1e-5f);
            }
        const struct { float *g, *m; int n; } weights[] = {{sum.we, momentum.we, kIn * kHid}, {sum.wb, momentum.wb, kHid * kHid}, {sum.wh, momentum.wh, kHid * kOut}};
        for (const auto &w : weights)
            for (int i = 0; i < w.n; ++i) {
                const float g = w.g[i] * k;
                w.m[i] = kMomentum * w.m[i] + g, w.g[i] = g + kMomentum * w.m[i];
            }
        mix_pair(sum);
        for (int i = 0; i < kIn; ++i)
            for (int j = 0; j < kHid; ++j) sum.we[i * kHid + j] *= input_gain(i);
        orthogonalise(sum.we, kIn, kHid), orthogonalise(sum.wb, kHid, kHid), orthogonalise(sum.wh, kHid, kOut);
        for (int i = 0; i < kIn; ++i)
            for (int j = 0; j < kHid; ++j) sum.we[i * kHid + j] *= input_gain(i);
        mix_pair(sum);
        const float muon = kMuonRate * schedule, shrink = muon * kInputL1;
        for (int i = 0; i < kIn * kHid; ++i) {
            const float w = net.we[i] - muon * sum.we[i];
            net.we[i] = std::copysign(std::max(std::fabs(w) - shrink, 0.f), w);
        }
        for (int i = 0; i < kHid * kHid; ++i) net.wb[i] -= muon * sum.wb[i];
        for (int i = 0; i < kHid * kOut; ++i) net.wh[i] -= muon * sum.wh[i];
        return norm;
    }
};
} // namespace learner
