#include "cpu_ppo.hpp"
#include "sme2_gemm.hpp"

#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <pthread.h>
#include <pthread/qos.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr float kHalfLog2Pi = 0.9189385332f;
constexpr float kLn2        = 0.69314718056f;
constexpr float kIllegal    = -1e30f;  // log-prob of a masked action, as FlashPPO writes it
constexpr uint32_t kMetrics = 5u;      // pg_loss, vf_loss, entropy, approx_kl, clipfrac
constexpr uint32_t kLanes   = 4u;      // samples per NEON vector in the loss

// exp(x) as 2^n * 2^f, with a degree-6 polynomial for 2^f on [-0.5, 0.5] (relative error under 2e-7). It has no
// branches or calls, so clang vectorizes the activation loops that use it.
inline float fast_exp(float x) {
    x = std::fmin(std::fmax(x, -87.0f), 88.0f);
    const float t = x * 1.44269504088896341f;
    const float n = (t + 12582912.0f) - 12582912.0f;  // t rounded to the nearest integer
    const float f = t - n;
    float p = 1.5403530393381606e-4f;
    p = p * f + 1.3333558146428443e-3f;
    p = p * f + 9.618129107628477e-3f;
    p = p * f + 5.550410866482158e-2f;
    p = p * f + 2.402265069591007e-1f;
    p = p * f + 6.931471805599453e-1f;
    p = p * f + 1.0f;
    return __builtin_bit_cast(float, __builtin_bit_cast(int32_t, p) + (static_cast<int32_t>(n) << 23));
}

inline float round_to_half(float x) { return static_cast<float>(static_cast<_Float16>(x)); }
inline float grad_half(float x) { return std::fmin(std::fmax(x, -1024.0f), 1024.0f); }  // mp_gh's clamp
inline float symlog(float x) { return std::copysign(std::log1p(std::fabs(x)), x); }
inline float symexp(float x) { return std::copysign(std::expm1(std::min(std::fabs(x), 20.0f)), x); }

// C[M, N] (+)= op(A) * op(B), row-major.
inline void gemm(bool ta, bool tb, uint32_t M, uint32_t N, uint32_t K, const float* A, uint32_t lda, const float* B,
                 uint32_t ldb, float beta, float* C, uint32_t ldc) {
    cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, static_cast<int>(M),
                static_cast<int>(N), static_cast<int>(K), 1.0f, A, static_cast<int>(lda), B, static_cast<int>(ldb),
                beta, C, static_cast<int>(ldc));
}

// fast_exp on 4 lanes.
inline float32x4_t exp4(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    const float32x4_t t = vmulq_n_f32(x, 1.44269504088896341f);
    const float32x4_t n = vrndnq_f32(t);
    const float32x4_t f = vsubq_f32(t, n);
    float32x4_t p = vdupq_n_f32(1.5403530393381606e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3333558146428443e-3f), p, f);
    p = vfmaq_f32(vdupq_n_f32(9.618129107628477e-3f), p, f);
    p = vfmaq_f32(vdupq_n_f32(5.550410866482158e-2f), p, f);
    p = vfmaq_f32(vdupq_n_f32(2.402265069591007e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(6.931471805599453e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, f);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}

// exp on 4 lanes for the activations: a degree-4 polynomial for 2^f (relative error 2.7e-6), far under the fp16
// rounding FlashPPO applies to them (4.9e-4).
inline float32x4_t exp4_act(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    const float32x4_t t = vmulq_n_f32(x, 1.44269504088896341f);
    const float32x4_t n = vrndnq_f32(t);
    const float32x4_t f = vsubq_f32(t, n);
    float32x4_t p = vdupq_n_f32(9.5701019081e-03f);
    p = vfmaq_f32(vdupq_n_f32(5.5917860319e-02f), p, f);
    p = vfmaq_f32(vdupq_n_f32(2.4024744828e-01f), p, f);
    p = vfmaq_f32(vdupq_n_f32(6.9312181474e-01f), p, f);
    p = vfmaq_f32(vdupq_n_f32(9.9999926145e-01f), p, f);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}

// 1 / x on 4 lanes: the reciprocal estimate refined by Newton steps (relative error 1.5e-5 after one, 2e-10 after
// two), which runs faster than a vector divide.
template <int Steps>
inline float32x4_t recip4(float32x4_t x) {
    float32x4_t r = vrecpeq_f32(x);
    for (int i = 0; i < Steps; ++i) r = vmulq_f32(r, vrecpsq_f32(x, r));
    return r;
}

// log(x) on 4 lanes for positive normal x: x = m * 2^e with m in [sqrt(1/2), sqrt(2)), and log(m) = 2 atanh(s),
// s = (m - 1) / (m + 1), |s| < 0.172, summed to s^9.
inline float32x4_t log4(float32x4_t x) {
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const int32x4_t   bits = vreinterpretq_s32_f32(x);
    int32x4_t   e = vsubq_s32(vshrq_n_s32(bits, 23), vdupq_n_s32(127));
    float32x4_t m = vreinterpretq_f32_s32(vorrq_s32(vandq_s32(bits, vdupq_n_s32(0x007fffff)), vdupq_n_s32(0x3f800000)));
    const uint32x4_t big = vcgeq_f32(m, vdupq_n_f32(1.41421356f));
    m = vbslq_f32(big, vmulq_n_f32(m, 0.5f), m);
    e = vsubq_s32(e, vreinterpretq_s32_u32(big));  // big lanes are -1 as integers
    const float32x4_t s  = vmulq_f32(vsubq_f32(m, one), recip4<2>(vaddq_f32(m, one)));
    const float32x4_t s2 = vmulq_f32(s, s);
    float32x4_t p = vdupq_n_f32(1.0f / 9.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 7.0f), p, s2);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 5.0f), p, s2);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 3.0f), p, s2);
    p = vfmaq_f32(one, p, s2);
    return vfmaq_f32(vmulq_f32(vaddq_f32(s, s), p), vcvtq_f32_s32(e), vdupq_n_f32(kLn2));
}

// grad_half on 4 lanes (a NaN becomes a bound, as with fmin and fmax).
inline float32x4_t grad_half4(float32x4_t x) {
    return vminnmq_f32(vmaxnmq_f32(x, vdupq_n_f32(-1024.0f)), vdupq_n_f32(1024.0f));
}

// Lanes r .. r + 3 that are below n.
inline uint32x4_t lanes_below(uint32_t r, uint32_t n) {
    const uint32x4_t lane = {0u, 1u, 2u, 3u};
    return vcltq_u32(vaddq_u32(vdupq_n_u32(r), lane), vdupq_n_u32(n));
}

// The action-mask bytes of 4 samples as lanes: all ones where the action is legal.
inline uint32x4_t legal4(const uint8_t* m) {
    uint32_t bits;
    std::memcpy(&bits, m, sizeof(bits));
    const uint32x4_t w = vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(bits))));
    return vtstq_u32(w, w);
}

// The sum of x[0, n).
inline float sum_first(const float* x, uint32_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 4u <= n; i += 4u) acc = vaddq_f32(acc, vld1q_f32(x + i));
    float t = vaddvq_f32(acc);
    for (; i < n; ++i) t += x[i];
    return t;
}

inline float16x4_t to_f16_clamped4(float32x4_t x) {
    const float32x4_t c = vminnmq_f32(vmaxnmq_f32(x, vdupq_n_f32(-65504.0f)), vdupq_n_f32(65504.0f));
    return vcvt_f16_f32(c);
}

// u += bias, then u = SiLU(u) and d = SiLU'(u), row by row (cols a multiple of 4), precise to about 2e-5.
void bias_silu(float* __restrict u, uint16_t* __restrict out_u16, float* __restrict d, const float* __restrict bias,
               uint32_t rows, uint32_t cols) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        const size_t off = static_cast<size_t>(r) * cols;
        float* ur = u + off;
        float* dr = d + off;
        for (uint32_t c = 0; c < cols; c += 4u) {
            const float32x4_t x   = vaddq_f32(vld1q_f32(ur + c), vld1q_f32(bias + c));
            const float32x4_t e   = exp4_act(vnegq_f32(x));
            const float32x4_t s   = recip4<1>(vaddq_f32(one, e));
            const float32x4_t act = vmulq_f32(x, s);
            if (out_u16 != nullptr) vst1_f16(reinterpret_cast<float16_t*>(out_u16 + off + c), to_f16_clamped4(act));
            else                    vst1q_f32(ur + c, act);
            // SiLU' = s (1 + x (1 - s)), with 1 - s as e s: no cancellation where s is near 1
            vst1q_f32(dr + c, vmulq_f32(s, vfmaq_f32(one, x, vmulq_f32(e, s))));
        }
    }
}

// g *= d elementwise, and acc[c] += column sums of the result (cols a multiple of 64: H is 64 or 128), the sums
// kept in registers.
void mul_colsum(float* __restrict g, uint16_t* __restrict out_g16, const float* __restrict d, float* __restrict acc,
                uint32_t rows, uint32_t cols) {
    constexpr uint32_t kVecs = 16u;
    for (uint32_t c0 = 0; c0 < cols; c0 += 4u * kVecs) {
        float32x4_t sum[kVecs];
        for (uint32_t i = 0; i < kVecs; ++i) sum[i] = vld1q_f32(acc + c0 + 4u * i);
        for (uint32_t r = 0; r < rows; ++r) {
            const size_t off = static_cast<size_t>(r) * cols + c0;
            float*       gr  = g + off;
            const float* dr  = d + off;
            for (uint32_t i = 0; i < kVecs; ++i) {
                const float32x4_t v = vmulq_f32(vld1q_f32(gr + 4u * i), vld1q_f32(dr + 4u * i));
                if (out_g16 != nullptr) vst1_f16(reinterpret_cast<float16_t*>(out_g16 + off + 4u * i), to_f16_clamped4(v));
                else                    vst1q_f32(gr + 4u * i, v);
                sum[i] = vaddq_f32(sum[i], v);
            }
        }
        for (uint32_t i = 0; i < kVecs; ++i) vst1q_f32(acc + c0 + 4u * i, sum[i]);
    }
}

// Job-wide values every thread reads: W matrices rounded to fp16 (as FlashPPO reads them) and the biases / loop gates.
struct Consts {
    uint32_t H = 0, K = 0, O = 0, O1 = 0, L_loop = 1;
    bool     use_sme2 = false;
    std::vector<float>    We, Wb, Wh;  // [H, K], [H, H], [O1, H] (actor rows, then the critic row)
    std::vector<float>    be, bb, bh;  // [H], [L_loop * H], [O1]
    std::vector<float>    gb;          // [L_loop * H] (used when L_loop > 1)
    std::vector<uint16_t> We_pack, Wb_pack, Wbt_pack, We_T_16, Wb_T_16, Wb_16, w_tmp;
    void load(const CpuPpoJob& j, uint32_t num_threads) {
        H = j.hidden; K = j.fp.obs_dim_pad; O = j.pp.actor_out_dim; O1 = O + 1u;
        L_loop = std::clamp(j.fp.loop_depth == 0u ? 1u : j.fp.loop_depth, 1u, MAX_LOOP_DEPTH);
        const bool force_sme2 = std::getenv("MP_CPU_PPO_SME2") != nullptr;
        use_sme2 = (L_loop == 1u) && mp::sme2::available_f16() && (H % 32u == 0u) && (K % 2u == 0u) &&
                   (num_threads <= 2u || force_sme2) && (std::getenv("MP_NO_CPU_PPO_F16") == nullptr);
        const float* w = j.weights;
        if (use_sme2) {
            const bool need_neon_fallback = mp::sme2::default_sme2_tickets() < 16;
            w_tmp.resize(static_cast<size_t>(H) * std::max(H, K));
            mp::sme2::f32_to_f16_bits(w + j.fp.w_enc_off, w_tmp.data(), static_cast<size_t>(H) * K);
            We_pack.resize(mp::sme2::packed_u16_size(H, K));
            mp::sme2::pack_rows_u16(w_tmp.data(), H, K, We_pack.data());
            if (need_neon_fallback) {
                We_T_16.resize(static_cast<size_t>(K) * H);
                mp::sme2::transpose_rm_u16(w_tmp.data(), H, K, We_T_16.data());
            }

            Wb_16.resize(static_cast<size_t>(H) * H);
            mp::sme2::f32_to_f16_bits(w + j.fp.w_blk_off, Wb_16.data(), static_cast<size_t>(H) * H);
            Wb_pack.resize(mp::sme2::packed_u16_size(H, H));
            Wbt_pack.resize(mp::sme2::packed_u16_size(H, H));
            mp::sme2::pack_rows_u16(Wb_16.data(), H, H, Wb_pack.data());
            mp::sme2::pack_transposed_u16(Wb_16.data(), H, H, Wbt_pack.data());
            if (need_neon_fallback) {
                Wb_T_16.resize(static_cast<size_t>(H) * H);
                mp::sme2::transpose_rm_u16(Wb_16.data(), H, H, Wb_T_16.data());
            }
        } else {
            auto load_f16_rounded = [](std::vector<float>& dst, const float* src, size_t n) {
                dst.resize(n);
                size_t i = 0;
                for (; i + 4u <= n; i += 4u) vst1q_f32(dst.data() + i, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(src + i))));
                for (; i < n; ++i) dst[i] = round_to_half(src[i]);
            };
            load_f16_rounded(We, w + j.fp.w_enc_off, static_cast<size_t>(H) * K);
            load_f16_rounded(Wb, w + j.fp.w_blk_off, static_cast<size_t>(H) * H);
        }
        Wh.resize(static_cast<size_t>(O1) * H);
        for (size_t i = 0; i < static_cast<size_t>(O) * H; i += 4u) {
            vst1q_f32(Wh.data() + i, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(w + j.fp.w_act_off + i))));
        }
        for (uint32_t c = 0; c < H; c += 4u) {
            vst1q_f32(Wh.data() + static_cast<size_t>(O) * H + c,
                      vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(w + j.fp.w_crt_off + c))));
        }
        be.assign(w + j.fp.b_enc_off, w + j.fp.b_enc_off + H);
        bb.resize(static_cast<size_t>(L_loop) * H);
        std::memcpy(bb.data(), w + j.fp.b_blk_off, H * sizeof(float));
        if (L_loop > 1u) {
            std::memcpy(bb.data() + H, w + j.fp.b_loop_off, static_cast<size_t>(L_loop - 1u) * H * sizeof(float));
            gb.assign(w + j.fp.g_loop_off, w + j.fp.g_loop_off + static_cast<size_t>(L_loop) * H);
        } else {
            gb.clear();
        }
        bh.resize(O1);
        for (uint32_t a = 0; a < O; ++a) bh[a] = w[j.fp.b_act_off + a];
        bh[O] = w[j.fp.b_crt_off];
    }
};

// One thread's activations for a chunk and its gradient sums over the whole job. The head's outputs and their
// gradients are kept transposed, [O1, R4] with R4 the chunk's rows rounded up to 4, and the loss's per-sample inputs
// are gathered into arrays, so the loss reads one value of 4 samples with one load.
struct Workspace {
    std::vector<float>    X, H0, D0, H1, D1, G, G2;
    std::vector<uint16_t> X16, H0_16, G16, G2_16, Apack;
    std::vector<float>    HL, SL, DL;               // [(L_loop + 1) * RH], [L_loop * RH], [L_loop * RH] when L_loop > 1
    std::vector<float>    HT, dHT;                  // [O1, R4]
    std::vector<float>    adv, old_lp, old_v, ret;  // [R4]: normalized advantage, and the value targets (symlog'd)
    std::vector<float>    rho_bar;                  // [R4]: V-Trace min(1, pi/mu) on 1-lagged deferred share
    std::vector<int32_t>  act;                      // [branches, R4] (discrete)
    std::vector<uint8_t>  legal;                    // [O, R4] (discrete, with an action mask)
    std::vector<uint32_t> src;
    std::vector<float>    dWe, dWb, dWh, dbe, dbb, dgb, dbh, dls, met;
    void reset(const Consts& k, uint32_t rows, uint32_t branches) {
        const uint32_t R4_u32 = (rows + kLanes - 1u) / kLanes * kLanes;
        const size_t   R4     = static_cast<size_t>(R4_u32);
        const size_t   RH     = R4 * k.H;
        if (k.use_sme2) {
            X16.resize(R4 * k.K);
            H0_16.resize(RH); G16.resize(RH); G2_16.resize(RH);
            Apack.resize(mp::sme2::packed_u16_size(R4_u32, std::max(k.K, k.H)));
        } else {
            X.resize(R4 * k.K);
        }
        H0.resize(RH); D0.resize(RH); H1.resize(RH); D1.resize(RH); G.resize(RH); G2.resize(RH);
        if (k.L_loop > 1u) {
            HL.resize(static_cast<size_t>(k.L_loop + 1u) * RH);
            SL.resize(static_cast<size_t>(k.L_loop) * RH);
            DL.resize(static_cast<size_t>(k.L_loop) * RH);
        }
        HT.resize(k.O1 * R4);
        dHT.resize(k.O1 * R4);
        adv.resize(R4); old_lp.resize(R4); old_v.resize(R4); ret.resize(R4);
        rho_bar.resize(R4);
        act.resize(branches * R4);
        legal.resize(k.O * R4);
        src.resize(R4);
        dWe.assign(static_cast<size_t>(k.H) * k.K, 0.0f);
        dWb.assign(static_cast<size_t>(k.H) * k.H, 0.0f);
        dWh.assign(static_cast<size_t>(k.O1) * k.H, 0.0f);
        dbe.assign(k.H, 0.0f);
        dbb.assign(static_cast<size_t>(k.L_loop) * k.H, 0.0f);
        dgb.assign(k.L_loop > 1u ? static_cast<size_t>(k.L_loop) * k.H : 0u, 0.0f);
        dbh.assign(k.O1, 0.0f);
        dls.assign(k.O, 0.0f);
        met.assign(kMetrics, 0.0f);
    }
};

// FlashPPO's sample numbering: timestep-major over the minibatch, through the epoch's permutation.
inline uint32_t map_sample(const CpuPpoJob& j, uint32_t n) {
    if (j.fp.contiguous != 0u) return n;
    const uint32_t t = n / j.fp.MB;
    return t * j.fp.B_total + j.perm[j.fp.mb_offset + (n - t * j.fp.MB)];
}

// Gathers the chunk's samples in FlashPPO's order: the obs rows (normalized and clamped as FlashPPO loads them) and
// the loss's inputs. Rows [R, R4) get neutral inputs, which the loss leaves out.
void gather(const CpuPpoJob& j, const Consts& k, Workspace& ts, uint32_t n0, uint32_t R, uint32_t R4) {
    const uint32_t K = k.K, O = k.O, K_br = j.pp.action_branches;
    const bool     use_rms    = j.fp.use_obs_rms != 0u;
    const bool     adv_contig = j.fp.adv_contiguous != 0u;
    const bool     disc       = !mp_is_continuous(j.pp.action_type);
    const bool     masked     = disc && j.pp.use_action_mask != 0u;
    const bool     sl         = j.pp.use_symlog != 0u;
    const float    adv_mean   = (j.pp.normalize_adv != 0u) ? j.metrics->adv_mean    : 0.0f;
    const float    adv_inv_std = (j.pp.normalize_adv != 0u) ? j.metrics->adv_inv_std : 1.0f;
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t src = map_sample(j, n0 + r);
        const uint32_t adv_src = adv_contig ? (n0 + r) : src;
        ts.src[r] = src;
        const uint16_t* o_u16 = j.obs + static_cast<size_t>(src) * K;
        if (k.use_sme2) {
            uint16_t* x16 = ts.X16.data() + static_cast<size_t>(r) * K;
            if (!use_rms) {
                std::memcpy(x16, o_u16, static_cast<size_t>(K) * sizeof(uint16_t));
            } else {
                const float16_t* o   = reinterpret_cast<const float16_t*>(o_u16);
                float16_t*       d16 = reinterpret_cast<float16_t*>(x16);
                for (uint32_t c = 0; c < K; ++c) {
                    const float v = (c < j.fp.obs_dim)
                        ? std::clamp((static_cast<float>(o[c]) - j.rms_mean[c]) * j.rms_inv_std[c], -10.0f, 10.0f)
                        : 0.0f;
                    d16[c] = static_cast<float16_t>(v);
                }
            }
        } else {
            const float16_t* o = reinterpret_cast<const float16_t*>(o_u16);
            float* x = ts.X.data() + static_cast<size_t>(r) * K;
            uint32_t c = 0;
            for (; c + 8u <= K; c += 8u) {
                const float16x8_t h8 = vld1q_f16(o + c);
                vst1q_f32(x + c,      vcvt_f32_f16(vget_low_f16(h8)));
                vst1q_f32(x + c + 4u, vcvt_f32_f16(vget_high_f16(h8)));
            }
            for (; c + 4u <= K; c += 4u) vst1q_f32(x + c, vcvt_f32_f16(vld1_f16(o + c)));
            for (; c < K; ++c) x[c] = static_cast<float>(o[c]);
            if (use_rms) {
                for (uint32_t c = 0; c < K; ++c) {
                    const float v = (c < j.fp.obs_dim)
                        ? std::clamp((x[c] - j.rms_mean[c]) * j.rms_inv_std[c], -10.0f, 10.0f) : 0.0f;
                    // Both gather_minibatch_obs_f16 and flash_load_obs4_s store the normalized
                    // input in half. Residual passes amplify an input mismatch across CPU/GPU.
                    x[c] = k.L_loop > 1u ? round_to_half(v) : v;
                }
            }
        }
        ts.adv[r]    = (j.advantages[adv_src] - adv_mean) * adv_inv_std;
        ts.old_lp[r] = j.old_logprobs[src];
        ts.old_v[r]  = sl ? symlog(j.old_values[src]) : j.old_values[src];
        ts.ret[r]    = sl ? symlog(j.returns[adv_src]) : j.returns[adv_src];
        if (disc) {
            const int32_t* act = static_cast<const int32_t*>(j.actions) + static_cast<size_t>(src) * K_br;
            for (uint32_t br = 0; br < K_br; ++br) ts.act[static_cast<size_t>(br) * R4 + r] = act[br];
        }
        if (masked) {
            const uint8_t* m = j.masks + static_cast<size_t>(src) * O;
            for (uint32_t a = 0; a < O; ++a) ts.legal[static_cast<size_t>(a) * R4 + r] = m[a];
        }
    }
    for (uint32_t r = R; r < R4; ++r) {
        ts.adv[r] = ts.old_lp[r] = ts.old_v[r] = ts.ret[r] = 0.0f;
        if (disc)
            for (uint32_t br = 0; br < K_br; ++br) ts.act[static_cast<size_t>(br) * R4 + r] = 0;
        if (masked)
            for (uint32_t a = 0; a < O; ++a) ts.legal[static_cast<size_t>(a) * R4 + r] = 1u;
    }
}

// The head's outputs plus their biases; rows [R, R4), which its product leaves unwritten, set to 0.
void add_head_bias(const Consts& k, Workspace& ts, uint32_t R, uint32_t R4) {
    for (uint32_t a = 0; a < k.O1; ++a) {
        float* h = ts.HT.data() + static_cast<size_t>(a) * R4;
        const float32x4_t b = vdupq_n_f32(k.bh[a]);
        uint32_t r = 0;
        for (; r + 4u <= R; r += 4u) vst1q_f32(h + r, vaddq_f32(vld1q_f32(h + r), b));
        for (; r < R; ++r) h[r] += k.bh[a];
        for (; r < R4; ++r) h[r] = 0.0f;
    }
}

// The clipped value loss, 4 samples at a time: its derivative by the value into the head gradient's last row.
void value_loss(const CpuPpoJob& j, const Consts& k, Workspace& ts, uint32_t R, uint32_t R4) {
    const float32x4_t zero = vdupq_n_f32(0.0f), half = vdupq_n_f32(0.5f);
    const float       v_clip_c = (j.pp.vf_clip_coef > 0.0f) ? j.pp.vf_clip_coef : j.pp.clip_coef;
    const float32x4_t clip = vdupq_n_f32(v_clip_c), nclip = vdupq_n_f32(-v_clip_c);
    const float32x4_t vf_c = vdupq_n_f32(j.pp.vf_coef);
    const float* val  = ts.HT.data() + static_cast<size_t>(k.O) * R4;
    float*       dval = ts.dHT.data() + static_cast<size_t>(k.O) * R4;
    float32x4_t  sum  = zero;
    for (uint32_t r = 0; r < R4; r += kLanes) {
        const uint32x4_t  valid  = lanes_below(r, R);
        const float32x4_t v      = vld1q_f32(val + r);
        const float32x4_t old_v  = vld1q_f32(ts.old_v.data() + r);
        const float32x4_t ret    = vld1q_f32(ts.ret.data() + r);
        const float32x4_t v_diff = vsubq_f32(v, ret);
        const float32x4_t vl_u   = vmulq_f32(v_diff, v_diff);
        const float32x4_t step   = vsubq_f32(v, old_v);
        const uint32x4_t  v_clip = vcgtq_f32(vabsq_f32(step), clip);
        const float32x4_t vc_d   = vsubq_f32(vaddq_f32(old_v, vminq_f32(vmaxq_f32(step, nclip), clip)), ret);
        const float32x4_t vl_c   = vmulq_f32(vc_d, vc_d);
        const uint32x4_t  use_c  = vandq_u32(v_clip, vcgtq_f32(vl_c, vl_u));
        sum = vaddq_f32(sum, vbslq_f32(valid, vmulq_f32(half, vbslq_f32(use_c, vl_c, vl_u)), zero));
        vst1q_f32(dval + r, vbslq_f32(vbicq_u32(valid, use_c), grad_half4(vmulq_f32(vf_c, v_diff)), zero));
    }
    ts.met[1] += vaddvq_f32(sum);
}

// Discrete and multi-discrete heads, 4 samples at a time: d(loss)/d(logit) into the head gradient (illegal actions
// and rows [R, R4) 0), and the policy's metrics. A branch with no legal action in a sample uses all of its actions,
// as FlashPPO does.
void loss_discrete(const CpuPpoJob& j, Workspace& ts, uint32_t R, uint32_t R4) {
    constexpr uint32_t kMaxHead = 16u;
    const uint32_t     K_br     = j.pp.action_branches;
    const bool         masked   = j.pp.use_action_mask != 0u;
    const float32x4_t  zero = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f), illegal = vdupq_n_f32(kIllegal);
    const float32x4_t  ent_c = vdupq_n_f32(j.pp.ent_coef), clip = vdupq_n_f32(j.pp.clip_coef);
    const float32x4_t  lo = vdupq_n_f32(1.0f - j.pp.clip_coef), hi = vdupq_n_f32(1.0f + j.pp.clip_coef);
    const uint32x4_t   all = vdupq_n_u32(~0u);
    float32x4_t pg_sum = zero, ent_sum = zero, kl_sum = zero, clip_sum = zero;
    float32x4_t lp[kMaxHead], pr[kMaxHead], ent_b[MAX_ACT_BRANCHES];
    uint32x4_t  ok[kMaxHead];
    int32x4_t   chosen[MAX_ACT_BRANCHES];
    for (uint32_t r = 0; r < R4; r += kLanes) {
        const uint32x4_t valid = lanes_below(r, R);
        float32x4_t new_lp = zero, ent = zero;
        uint32_t off = 0;
        for (uint32_t br = 0; br < K_br; ++br) {
            const uint32_t bs = j.pp.branch_sizes[br];
            const float*   lg = ts.HT.data() + static_cast<size_t>(off) * R4 + r;  // logit a of the 4: lg[a * R4]
            uint32x4_t any = vdupq_n_u32(0u);
            for (uint32_t a = 0; a < bs; ++a) {
                ok[off + a] = masked ? legal4(ts.legal.data() + static_cast<size_t>(off + a) * R4 + r) : all;
                any = vorrq_u32(any, ok[off + a]);
            }
            float32x4_t max_l = vdupq_n_f32(-1e30f);
            for (uint32_t a = 0; a < bs; ++a) {
                ok[off + a] = vornq_u32(ok[off + a], any);
                max_l = vbslq_f32(ok[off + a], vmaxq_f32(max_l, vld1q_f32(lg + static_cast<size_t>(a) * R4)), max_l);
            }
            float32x4_t sum_e = zero;
            for (uint32_t a = 0; a < bs; ++a) {
                pr[off + a] = vbslq_f32(ok[off + a], exp4(vsubq_f32(vld1q_f32(lg + static_cast<size_t>(a) * R4), max_l)), zero);
                sum_e = vaddq_f32(sum_e, pr[off + a]);
            }
            const float32x4_t lse = vaddq_f32(max_l, log4(sum_e));
            const float32x4_t inv = recip4<2>(sum_e);
            chosen[br] = vld1q_s32(ts.act.data() + static_cast<size_t>(br) * R4 + r);
            float32x4_t eb = zero;
            for (uint32_t a = 0; a < bs; ++a) {
                const float32x4_t l = vsubq_f32(vld1q_f32(lg + static_cast<size_t>(a) * R4), lse);
                pr[off + a] = vmulq_f32(pr[off + a], inv);
                lp[off + a] = vbslq_f32(ok[off + a], l, illegal);
                eb = vfmsq_f32(eb, pr[off + a], vbslq_f32(ok[off + a], l, zero));
                new_lp = vaddq_f32(new_lp, vbslq_f32(vceqq_s32(chosen[br], vdupq_n_s32(static_cast<int32_t>(a))),
                                                     lp[off + a], zero));
            }
            ent_b[br] = eb;
            ent = vaddq_f32(ent, eb);
            off += bs;
        }
        // The clipped policy loss; g_logp is its derivative by the new log-prob.
        const float32x4_t adv       = vld1q_f32(ts.adv.data() + r);
        const float32x4_t log_ratio = vsubq_f32(new_lp, vld1q_f32(ts.old_lp.data() + r));
        const float32x4_t ratio     = exp4(vminq_f32(vmaxq_f32(log_ratio, vdupq_n_f32(-20.0f)), vdupq_n_f32(20.0f)));
        if (j.vtrace_lag != 0u) vst1q_f32(ts.rho_bar.data() + r, vminq_f32(one, ratio));
        const float32x4_t pg1       = vmulq_f32(vnegq_f32(adv), ratio);
        const uint32x4_t  pg_clip   = vcgtq_f32(vabsq_f32(vsubq_f32(ratio, one)), clip);
        const float32x4_t pg2       = vmulq_f32(vnegq_f32(adv), vminq_f32(vmaxq_f32(ratio, lo), hi));
        const uint32x4_t  use_clip  = vandq_u32(pg_clip, vcgtq_f32(pg2, pg1));
        pg_sum   = vaddq_f32(pg_sum, vbslq_f32(valid, vbslq_f32(use_clip, pg2, pg1), zero));
        ent_sum  = vaddq_f32(ent_sum, vbslq_f32(valid, ent, zero));
        kl_sum   = vaddq_f32(kl_sum, vbslq_f32(valid, vsubq_f32(vsubq_f32(ratio, one), log_ratio), zero));
        clip_sum = vaddq_f32(clip_sum, vbslq_f32(vandq_u32(valid, pg_clip), one, zero));
        const float32x4_t g_logp = vbslq_f32(vbicq_u32(valid, use_clip), pg1, zero);
        off = 0;
        for (uint32_t br = 0; br < K_br; ++br) {
            const uint32_t bs = j.pp.branch_sizes[br];
            float*         dl = ts.dHT.data() + static_cast<size_t>(off) * R4 + r;
            for (uint32_t a = 0; a < bs; ++a) {
                const float32x4_t p   = pr[off + a];
                const float32x4_t ind = vbslq_f32(vceqq_s32(chosen[br], vdupq_n_s32(static_cast<int32_t>(a))), one, zero);
                const float32x4_t g   = vfmaq_f32(vmulq_f32(g_logp, vsubq_f32(ind, p)), vmulq_f32(ent_c, p),
                                                  vaddq_f32(lp[off + a], ent_b[br]));
                vst1q_f32(dl + static_cast<size_t>(a) * R4, vbslq_f32(vandq_u32(valid, ok[off + a]), grad_half4(g), zero));
            }
            off += bs;
        }
    }
    ts.met[0] += vaddvq_f32(pg_sum);
    ts.met[2] += vaddvq_f32(ent_sum);
    ts.met[3] += vaddvq_f32(kl_sum);
    ts.met[4] += vaddvq_f32(clip_sum);
}

// The clipped policy loss of one sample from its new log-prob; returns g_logp, the loss's derivative by it.
inline float policy_terms(const CpuPpoJob& j, float new_lp, float old_lp, float adv, float* met, float* out_rho_bar) {
    const float clip_c    = j.pp.clip_coef;
    const float log_ratio = new_lp - old_lp;
    const float ratio     = fast_exp(std::clamp(log_ratio, -20.0f, 20.0f));
    if (out_rho_bar != nullptr) *out_rho_bar = std::min(1.0f, ratio);
    const float pg1       = -adv * ratio;
    const bool  pg_clip   = std::fabs(ratio - 1.0f) > clip_c;
    const float pg2       = -adv * std::clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
    const bool  use_clip  = pg_clip && pg2 > pg1;
    met[0] += use_clip ? pg2 : pg1;
    met[3] += (ratio - 1.0f) - log_ratio;
    met[4] += pg_clip ? 1.0f : 0.0f;
    return use_clip ? 0.0f : -adv * ratio;
}

// Continuous heads (Gaussian, optionally tanh-squashed), one sample: d[dim] for the means and dls[dim] += the
// log_std gradient.
void loss_continuous(const CpuPpoJob& j, const float* mu, float* d, float* dls, uint32_t src, float adv, float old_lp,
                     float* met, float* out_rho_bar) {
    const uint32_t D        = j.pp.action_branches;
    const bool     squashed = j.pp.action_type == ACT_CONTINUOUS_TANH;
    const float*   act      = static_cast<const float*>(j.actions) + static_cast<size_t>(src) * D;
    const float*   log_s    = j.weights + j.fp.log_std_off;
    float u_row[16];
    float new_lp = 0.0f, ent = 0.0f;
    for (uint32_t k = 0; k < D; ++k) {
        const float ls    = std::clamp(log_s[k], -4.0f, 1.5f);
        const float inv_s = std::exp(-ls);
        float raw_a   = act[k];
        float log_det = 0.0f;
        if (squashed) {
            const float ac = std::clamp(raw_a, -0.99991f, 0.99991f);
            raw_a = 0.5f * std::log((1.0f + ac) / (1.0f - ac));
            const float ax = std::fabs(raw_a);
            log_det = 2.0f * (kLn2 - ax - std::log(1.0f + std::exp(-2.0f * ax)));
        }
        const float u = (raw_a - mu[k]) * inv_s;
        u_row[k] = u;
        new_lp += -0.5f * u * u - ls - kHalfLog2Pi - log_det;
        ent += ls + 0.5f + kHalfLog2Pi;
    }
    met[2] += ent;
    const float g_logp = policy_terms(j, new_lp, old_lp, adv, met, out_rho_bar);
    for (uint32_t k = 0; k < D; ++k) {
        const float u      = u_row[k];
        const float raw_ls = log_s[k];
        const float ls     = std::clamp(raw_ls, -4.0f, 1.5f);
        d[k] = grad_half(g_logp * u * std::exp(-ls));
        dls[k] += (raw_ls > -4.0f && raw_ls < 1.5f) ? (g_logp * (u * u - 1.0f) - j.pp.ent_coef) : 0.0f;
    }
}

void apply_vtrace_ret(const CpuPpoJob& j, const Consts& k, Workspace& ts, uint32_t n0, uint32_t R, uint32_t R4) {
    const float* val        = ts.HT.data() + static_cast<size_t>(k.O) * R4;
    const bool   sl         = j.pp.use_symlog != 0u;
    const bool   adv_contig = j.fp.adv_contiguous != 0u;
    for (uint32_t r = 0; r < R; ++r) {
        if (sl) {
            const uint32_t r_idx = adv_contig ? (n0 + r) : ts.src[r];
            const float v_raw  = symexp(val[r]);
            const float vt_raw = v_raw + ts.rho_bar[r] * (j.returns[r_idx] - v_raw);
            ts.ret[r] = symlog(vt_raw);
        } else {
            const float v_pred = val[r];
            ts.ret[r] = v_pred + ts.rho_bar[r] * (ts.ret[r] - v_pred);
        }
    }
}

// Fused register-pinned NEON head forward + bias for H=64, O1 <= 9 (eliminates cblas_sgemm + add_head_bias pass).
void heads_fwd_bias_h64_neon(const Consts& k, const float* __restrict H1, Workspace& ts, uint32_t R, uint32_t R4) {
    const uint32_t O1 = k.O1;
    float* __restrict HT       = ts.HT.data();
    for (uint32_t a = 0; a < O1; ++a) {
        const float* __restrict wa = k.Wh.data() + static_cast<size_t>(a) * 64u;
        const float ba = k.bh[a];
        float32x4_t w[16];
        for (uint32_t q = 0; q < 16u; ++q) w[q] = vld1q_f32(wa + q * 4u);
        float* __restrict dst = HT + static_cast<size_t>(a) * R4;
        uint32_t r = 0;
        for (; r + 4u <= R; r += 4u) {
            float out[4];
            for (uint32_t s = 0; s < 4u; ++s) {
                const float* __restrict x = H1 + static_cast<size_t>(r + s) * 64u;
                float32x4_t s0 = vmulq_f32(vld1q_f32(x +  0u), w[0]);
                float32x4_t s1 = vmulq_f32(vld1q_f32(x +  4u), w[1]);
                float32x4_t s2 = vmulq_f32(vld1q_f32(x +  8u), w[2]);
                float32x4_t s3 = vmulq_f32(vld1q_f32(x + 12u), w[3]);
                for (uint32_t q = 4u; q < 16u; q += 4u) {
                    s0 = vfmaq_f32(s0, vld1q_f32(x + (q + 0u) * 4u), w[q + 0u]);
                    s1 = vfmaq_f32(s1, vld1q_f32(x + (q + 1u) * 4u), w[q + 1u]);
                    s2 = vfmaq_f32(s2, vld1q_f32(x + (q + 2u) * 4u), w[q + 2u]);
                    s3 = vfmaq_f32(s3, vld1q_f32(x + (q + 3u) * 4u), w[q + 3u]);
                }
                out[s] = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) + ba;
            }
            vst1q_f32(dst + r, vld1q_f32(out));
        }
        for (; r < R; ++r) {
            const float* __restrict x = H1 + static_cast<size_t>(r) * 64u;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (uint32_t q = 0; q < 16u; ++q) acc = vfmaq_f32(acc, vld1q_f32(x + q * 4u), w[q]);
            dst[r] = vaddvq_f32(acc) + ba;
        }
        for (; r < R4; ++r) dst[r] = 0.0f;
    }
}

// Fused register-pinned NEON head backward (dWh + dbh + dX -> G) in ONE pass over H1 for H=64, O1 <= 9.
void heads_bwd_all_h64_neon(const Consts& k, const float* __restrict H1, Workspace& ts, uint32_t R, uint32_t R4) {
    const uint32_t O1          = k.O1;
    const float* __restrict dH = ts.dHT.data();
    float* __restrict G        = ts.G.data();

    // 1. dX (G [R, 64] = dHT^T @ Wh) + dbh [O1]
    for (uint32_t a = 0; a < O1; ++a) ts.dbh[a] += sum_first(dH + static_cast<size_t>(a) * R4, R);

    for (uint32_t r = 0; r < R; ++r) {
        float* __restrict gr = G + static_cast<size_t>(r) * 64u;
        const float d0 = dH[r];
        const float* __restrict w0 = k.Wh.data();
        float32x4_t g[16];
        for (uint32_t q = 0; q < 16u; ++q) g[q] = vmulq_n_f32(vld1q_f32(w0 + q * 4u), d0);
        for (uint32_t a = 1u; a < O1; ++a) {
            const float da = dH[static_cast<size_t>(a) * R4 + r];
            const float* __restrict wa = k.Wh.data() + static_cast<size_t>(a) * 64u;
            for (uint32_t q = 0; q < 16u; ++q) g[q] = vfmaq_n_f32(g[q], vld1q_f32(wa + q * 4u), da);
        }
        for (uint32_t q = 0; q < 16u; ++q) vst1q_f32(gr + q * 4u, g[q]);
    }

    // 2. dWh [O1, 64] += dHT [O1, R] @ H1 [R, 64]
    for (uint32_t a = 0; a < O1; ++a) {
        const float* __restrict da_row = dH + static_cast<size_t>(a) * R4;
        float* __restrict dw_row       = ts.dWh.data() + static_cast<size_t>(a) * 64u;
        float32x4_t dw[16];
        for (uint32_t q = 0; q < 16u; ++q) dw[q] = vld1q_f32(dw_row + q * 4u);
        for (uint32_t r = 0; r < R; ++r) {
            const float da = da_row[r];
            const float* __restrict x = H1 + static_cast<size_t>(r) * 64u;
            for (uint32_t q = 0; q < 16u; ++q) dw[q] = vfmaq_n_f32(dw[q], vld1q_f32(x + q * 4u), da);
        }
        for (uint32_t q = 0; q < 16u; ++q) vst1q_f32(dw_row + q * 4u, dw[q]);
    }
}

// Forward, loss and backward for samples [n0, n0 + R) of the job, added to the thread's sums.
void process_chunk(const CpuPpoJob& j, const Consts& k, Workspace& ts, uint32_t n0, uint32_t R) {
    const uint32_t H = k.H, K = k.K, O = k.O, O1 = k.O1, L_loop = k.L_loop;
    const uint32_t R4 = (R + kLanes - 1u) / kLanes * kLanes;
    const size_t   RH = static_cast<size_t>(R4) * H;
    gather(j, k, ts, n0, R, R4);
    // Forward; the head's outputs transposed.
    const float* head_in = ts.H1.data();
    if (L_loop == 1u) {
        if (k.use_sme2) {
            mp::sme2::Sme2Ticket tk;
            if (tk.held) {
                mp::sme2::pack_rows_u16(ts.X16.data(), R, K, ts.Apack.data());
                mp::sme2::gemm_nt_packed_f16(R, H, K, ts.Apack.data(), k.We_pack.data(), false, ts.H0.data());
                bias_silu(ts.H0.data(), ts.H0_16.data(), ts.D0.data(), k.be.data(), R, H);
                mp::sme2::pack_rows_u16(ts.H0_16.data(), R, H, ts.Apack.data());
                mp::sme2::gemm_nt_packed_f16(R, H, H, ts.Apack.data(), k.Wb_pack.data(), false, ts.H1.data());
            } else {
                mp::sme2::neon_gemm_nn_f16(R, H, K, ts.X16.data(), k.We_T_16.data(), false, ts.H0.data());
                bias_silu(ts.H0.data(), ts.H0_16.data(), ts.D0.data(), k.be.data(), R, H);
                mp::sme2::neon_gemm_nn_f16(R, H, H, ts.H0_16.data(), k.Wb_T_16.data(), false, ts.H1.data());
            }
            bias_silu(ts.H1.data(), nullptr, ts.D1.data(), k.bb.data(), R, H);
        } else {
            gemm(false, true, R, H, K, ts.X.data(), K, k.We.data(), K, 0.0f, ts.H0.data(), H);
            bias_silu(ts.H0.data(), nullptr, ts.D0.data(), k.be.data(), R, H);
            gemm(false, true, R, H, H, ts.H0.data(), H, k.Wb.data(), H, 0.0f, ts.H1.data(), H);
            bias_silu(ts.H1.data(), nullptr, ts.D1.data(), k.bb.data(), R, H);
        }
        if (H == 64u && O1 <= 9u && R <= 640u) {
            heads_fwd_bias_h64_neon(k, ts.H1.data(), ts, R, R4);
        } else {
            gemm(false, true, O1, R, H, k.Wh.data(), H, ts.H1.data(), H, 0.0f, ts.HT.data(), R4);
            add_head_bias(k, ts, R, R4);
        }
    } else {
        gemm(false, true, R, H, K, ts.X.data(), K, k.We.data(), K, 0.0f, ts.H0.data(), H);
        bias_silu(ts.H0.data(), nullptr, ts.D0.data(), k.be.data(), R, H);
        const float32x4_t one = vdupq_n_f32(1.0f);
        float* h_base = ts.HL.data();
        for (size_t i = 0; i < static_cast<size_t>(R) * H; i += 4u)
            vst1q_f32(h_base + i, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(ts.H0.data() + i))));
        for (uint32_t li = 0u; li < L_loop; ++li) {
            const float* h_cur  = ts.HL.data() + li * RH;
            float*       h_next = ts.HL.data() + (li + 1u) * RH;
            float*       s_cur  = ts.SL.data() + li * RH;
            float*       d_cur  = ts.DL.data() + li * RH;
            const float* b_cur  = k.bb.data() + static_cast<size_t>(li) * H;
            const float* g_cur  = k.gb.data() + static_cast<size_t>(li) * H;
            gemm(false, true, R, H, H, h_cur, H, k.Wb.data(), H, 0.0f, ts.H1.data(), H);
            for (uint32_t r = 0u; r < R; ++r) {
                const size_t ro = static_cast<size_t>(r) * H;
                for (uint32_t c = 0u; c < H; c += 4u) {
                    const float32x4_t pre = vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(ts.H1.data() + ro + c)));
                    const float32x4_t u   = vaddq_f32(pre, vld1q_f32(b_cur + c));
                    const float32x4_t e   = exp4(vnegq_f32(u));
                    const float32x4_t sig = recip4<2>(vaddq_f32(one, e));
                    const float32x4_t sil = vmulq_f32(u, sig);
                    const float32x4_t dsi = vmulq_f32(sig, vfmaq_f32(one, u, vmulq_f32(e, sig)));
                    const float32x4_t hn  = vfmaq_f32(vld1q_f32(h_cur + ro + c), vld1q_f32(g_cur + c), sil);
                    vst1q_f32(s_cur  + ro + c, sil);
                    vst1q_f32(d_cur  + ro + c, dsi);
                    vst1q_f32(h_next + ro + c, vcvt_f32_f16(vcvt_f16_f32(hn)));
                }
            }
        }
        head_in = ts.HL.data() + L_loop * RH;
        if (H == 64u && O1 <= 9u && R <= 640u) {
            heads_fwd_bias_h64_neon(k, head_in, ts, R, R4);
        } else {
            gemm(false, true, O1, R, H, k.Wh.data(), H, head_in, H, 0.0f, ts.HT.data(), R4);
            add_head_bias(k, ts, R, R4);
        }
    }
    // Loss: d(loss)/d(head outputs) per sample (policy loss first so --vtrace-lag reuses pi/mu ratios at zero cost).
    if (mp_is_continuous(j.pp.action_type)) {
        float mu[16], d[16];
        const bool vt = j.vtrace_lag != 0u;
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t a = 0; a < O; ++a) {
                mu[a] = ts.HT[static_cast<size_t>(a) * R4 + r];
                d[a]  = 0.0f;
            }
            loss_continuous(j, mu, d, ts.dls.data(), ts.src[r], ts.adv[r], ts.old_lp[r], ts.met.data(),
                            vt ? &ts.rho_bar[r] : nullptr);
            for (uint32_t a = 0; a < O; ++a) ts.dHT[static_cast<size_t>(a) * R4 + r] = d[a];
        }
    } else {
        loss_discrete(j, ts, R, R4);
    }
    if (j.vtrace_lag != 0u) apply_vtrace_ret(j, k, ts, n0, R, R4);
    value_loss(j, k, ts, R, R4);
    // Backward: heads, then the block (1-pass or L_loop-pass residual), then the encoder.
    if (L_loop == 1u) {
        if (H == 64u && O1 <= 9u && R <= 640u) {
            heads_bwd_all_h64_neon(k, ts.H1.data(), ts, R, R4);
        } else {
            gemm(false, false, O1, H, R, ts.dHT.data(), R4, ts.H1.data(), H, 1.0f, ts.dWh.data(), H);
            for (uint32_t a = 0; a < O1; ++a) ts.dbh[a] += sum_first(ts.dHT.data() + static_cast<size_t>(a) * R4, R);
            gemm(true, false, R, H, O1, ts.dHT.data(), R4, k.Wh.data(), H, 0.0f, ts.G.data(), H);
        }
        if (k.use_sme2) {
            mul_colsum(ts.G.data(), ts.G16.data(), ts.D1.data(), ts.dbb.data(), R, H);
            mp::sme2::Sme2Ticket tk;
            if (tk.held) {
                mp::sme2::gemm_tn_acc_f16(R, H, H, ts.G16.data(), ts.H0_16.data(), ts.dWb.data());
                mp::sme2::pack_rows_u16(ts.G16.data(), R, H, ts.Apack.data());
                mp::sme2::gemm_nt_packed_f16(R, H, H, ts.Apack.data(), k.Wbt_pack.data(), false, ts.G2.data());
                mul_colsum(ts.G2.data(), ts.G2_16.data(), ts.D0.data(), ts.dbe.data(), R, H);
                mp::sme2::gemm_tn_acc_f16(R, H, K, ts.G2_16.data(), ts.X16.data(), ts.dWe.data());
            } else {
                mp::sme2::neon_gemm_tn_acc_f16(R, H, H, ts.G16.data(), ts.H0_16.data(), ts.dWb.data());
                mp::sme2::neon_gemm_nn_f16(R, H, H, ts.G16.data(), k.Wb_16.data(), false, ts.G2.data());
                mul_colsum(ts.G2.data(), ts.G2_16.data(), ts.D0.data(), ts.dbe.data(), R, H);
                mp::sme2::neon_gemm_tn_acc_f16(R, H, K, ts.G2_16.data(), ts.X16.data(), ts.dWe.data());
            }
        } else {
            mul_colsum(ts.G.data(), nullptr, ts.D1.data(), ts.dbb.data(), R, H);
            gemm(true, false, H, H, R, ts.G.data(), H, ts.H0.data(), H, 1.0f, ts.dWb.data(), H);
            gemm(false, false, R, H, H, ts.G.data(), H, k.Wb.data(), H, 0.0f, ts.G2.data(), H);
            mul_colsum(ts.G2.data(), nullptr, ts.D0.data(), ts.dbe.data(), R, H);
            gemm(true, false, H, K, R, ts.G2.data(), H, ts.X.data(), K, 1.0f, ts.dWe.data(), K);
        }
    } else {
        if (H == 64u && O1 <= 9u && R <= 640u) {
            heads_bwd_all_h64_neon(k, head_in, ts, R, R4);
        } else {
            gemm(false, false, O1, H, R, ts.dHT.data(), R4, head_in, H, 1.0f, ts.dWh.data(), H);
            for (uint32_t a = 0; a < O1; ++a) ts.dbh[a] += sum_first(ts.dHT.data() + static_cast<size_t>(a) * R4, R);
            gemm(true, false, R, H, O1, ts.dHT.data(), R4, k.Wh.data(), H, 0.0f, ts.G.data(), H);
        }
        for (size_t i = 0; i < static_cast<size_t>(R) * H; i += 4u)
            vst1q_f32(ts.G.data() + i, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(ts.G.data() + i))));
        for (int li = static_cast<int>(L_loop) - 1; li >= 0; --li) {
            const uint32_t uli   = static_cast<uint32_t>(li);
            const float*   h_cur = ts.HL.data() + uli * RH;
            const float*   s_cur = ts.SL.data() + uli * RH;
            const float*   d_cur = ts.DL.data() + uli * RH;
            const float*   g_cur = k.gb.data() + static_cast<size_t>(uli) * H;
            float*         dbb_r = ts.dbb.data() + static_cast<size_t>(uli) * H;
            float*         dgb_r = ts.dgb.data() + static_cast<size_t>(uli) * H;
            for (uint32_t c0 = 0u; c0 < H; c0 += 16u) {
                float32x4_t sb0 = vld1q_f32(dbb_r + c0 +  0u), sb1 = vld1q_f32(dbb_r + c0 +  4u);
                float32x4_t sb2 = vld1q_f32(dbb_r + c0 +  8u), sb3 = vld1q_f32(dbb_r + c0 + 12u);
                float32x4_t sg0 = vld1q_f32(dgb_r + c0 +  0u), sg1 = vld1q_f32(dgb_r + c0 +  4u);
                float32x4_t sg2 = vld1q_f32(dgb_r + c0 +  8u), sg3 = vld1q_f32(dgb_r + c0 + 12u);
                const float32x4_t gv0 = vld1q_f32(g_cur + c0 +  0u), gv1 = vld1q_f32(g_cur + c0 +  4u);
                const float32x4_t gv2 = vld1q_f32(g_cur + c0 +  8u), gv3 = vld1q_f32(g_cur + c0 + 12u);
                for (uint32_t r = 0u; r < R; ++r) {
                    const size_t ro = static_cast<size_t>(r) * H + c0;
                    const float32x4_t dh0 = vld1q_f32(ts.G.data() + ro +  0u), dh1 = vld1q_f32(ts.G.data() + ro +  4u);
                    const float32x4_t dh2 = vld1q_f32(ts.G.data() + ro +  8u), dh3 = vld1q_f32(ts.G.data() + ro + 12u);
                    const float32x4_t dg0 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(dh0, vld1q_f32(s_cur + ro +  0u))));
                    const float32x4_t dg1 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(dh1, vld1q_f32(s_cur + ro +  4u))));
                    const float32x4_t dg2 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(dh2, vld1q_f32(s_cur + ro +  8u))));
                    const float32x4_t dg3 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(dh3, vld1q_f32(s_cur + ro + 12u))));
                    const float32x4_t du0 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(vmulq_f32(dh0, gv0), vld1q_f32(d_cur + ro +  0u))));
                    const float32x4_t du1 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(vmulq_f32(dh1, gv1), vld1q_f32(d_cur + ro +  4u))));
                    const float32x4_t du2 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(vmulq_f32(dh2, gv2), vld1q_f32(d_cur + ro +  8u))));
                    const float32x4_t du3 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(vmulq_f32(dh3, gv3), vld1q_f32(d_cur + ro + 12u))));
                    vst1q_f32(ts.G2.data() + ro +  0u, du0); vst1q_f32(ts.G2.data() + ro +  4u, du1);
                    vst1q_f32(ts.G2.data() + ro +  8u, du2); vst1q_f32(ts.G2.data() + ro + 12u, du3);
                    sb0 = vaddq_f32(sb0, du0); sb1 = vaddq_f32(sb1, du1);
                    sb2 = vaddq_f32(sb2, du2); sb3 = vaddq_f32(sb3, du3);
                    sg0 = vaddq_f32(sg0, dg0); sg1 = vaddq_f32(sg1, dg1);
                    sg2 = vaddq_f32(sg2, dg2); sg3 = vaddq_f32(sg3, dg3);
                }
                vst1q_f32(dbb_r + c0 +  0u, sb0); vst1q_f32(dbb_r + c0 +  4u, sb1);
                vst1q_f32(dbb_r + c0 +  8u, sb2); vst1q_f32(dbb_r + c0 + 12u, sb3);
                vst1q_f32(dgb_r + c0 +  0u, sg0); vst1q_f32(dgb_r + c0 +  4u, sg1);
                vst1q_f32(dgb_r + c0 +  8u, sg2); vst1q_f32(dgb_r + c0 + 12u, sg3);
            }
            gemm(true, false, H, H, R, ts.G2.data(), H, h_cur, H, 1.0f, ts.dWb.data(), H);
            gemm(false, false, R, H, H, ts.G2.data(), H, k.Wb.data(), H, 1.0f, ts.G.data(), H);
            if (uli > 0u) {
                for (size_t i = 0; i < static_cast<size_t>(R) * H; i += 4u)
                    vst1q_f32(ts.G.data() + i, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(ts.G.data() + i))));
            }
        }
        mul_colsum(ts.G.data(), nullptr, ts.D0.data(), ts.dbe.data(), R, H);
        gemm(true, false, H, K, R, ts.G.data(), H, ts.X.data(), K, 1.0f, ts.dWe.data(), K);
    }
}

}  // namespace

constexpr uint32_t kChunksPerThread = 3u;
constexpr uint32_t kMinChunkRows    = 64u;

struct CpuPpo::Impl {
    uint32_t                 chunk_rows;
    std::vector<std::thread> workers;
    std::vector<Workspace> states;  // [0] is the caller's
    std::mutex               mu;
    std::condition_variable  cv_start, cv_done;
    uint64_t                 generation = 0;
    uint32_t                 running    = 0;
    bool                     stopping   = false;
    const CpuPpoJob*         job        = nullptr;
    Consts                   consts;
    uint32_t                 num_chunks = 0;
    uint32_t                 job_chunk  = 0;  // this job's rows per chunk: enough chunks to keep every thread busy
    std::atomic<uint32_t>    next_chunk{0};

    void work(Workspace& ts) {
        const CpuPpoJob& j = *job;
        ts.reset(consts, chunk_rows, j.pp.action_branches);
        for (;;) {
            const uint32_t c = next_chunk.fetch_add(1u, std::memory_order_relaxed);
            if (c >= num_chunks) break;
            const uint32_t n0 = j.n_begin + c * job_chunk;
            process_chunk(j, consts, ts, n0, std::min(job_chunk, j.n_end - n0));
        }
    }

    void worker_loop(uint32_t idx) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_start.wait(lk, [&] { return stopping || generation != seen; });
                if (stopping) return;
                seen = generation;
            }
            work(states[idx]);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--running == 0u) cv_done.notify_one();
            }
        }
    }
};

CpuPpo::CpuPpo(uint32_t workers, uint32_t chunk_rows) : impl_(new Impl) {
    impl_->chunk_rows = std::max(1u, chunk_rows);
    impl_->states.resize(workers + 1u);
    for (uint32_t i = 0; i < workers; ++i) impl_->workers.emplace_back([this, i] { impl_->worker_loop(i + 1u); });
}

CpuPpo::~CpuPpo() {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stopping = true;
    }
    impl_->cv_start.notify_all();
    for (auto& t : impl_->workers) t.join();
}

uint32_t CpuPpo::threads() const { return static_cast<uint32_t>(impl_->workers.size()) + 1u; }

void CpuPpo::run(const CpuPpoJob& job) {
    Impl& m = *impl_;
    float* out = job.partial;
    const FlashPpoParams& fp = job.fp;
    std::memset(out, 0, (static_cast<size_t>(fp.padded_params) + 8u) * sizeof(float));
    if (job.n_end <= job.n_begin) return;

    m.consts.load(job, threads());
    m.job        = &job;
    // About kChunksPerThread chunks per thread (so a late thread holds up little), rounded to 32 rows, at most chunk_rows.
    const uint32_t rows = job.n_end - job.n_begin;
    const uint32_t per  = (rows + threads() * kChunksPerThread - 1u) / (threads() * kChunksPerThread);
    m.job_chunk  = std::clamp((per + 31u) / 32u * 32u, std::min(kMinChunkRows, m.chunk_rows), m.chunk_rows);
    m.num_chunks = (rows + m.job_chunk - 1u) / m.job_chunk;
    m.next_chunk.store(0u, std::memory_order_relaxed);
    const uint32_t helpers = std::min(static_cast<uint32_t>(m.workers.size()), m.num_chunks - 1u);
    if (helpers > 0u) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.running = static_cast<uint32_t>(m.workers.size());
            ++m.generation;
        }
        m.cv_start.notify_all();
    }
    m.work(m.states[0]);
    if (helpers > 0u) {
        std::unique_lock<std::mutex> lk(m.mu);
        m.cv_done.wait(lk, [&] { return m.running == 0u; });
    }

    // Sum the threads' gradients into the partial row at the parameters' offsets.
    auto add_vec = [](float* dst, const float* src, size_t n) {
        size_t i = 0;
        for (; i + 4u <= n; i += 4u) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        for (; i < n; ++i) dst[i] += src[i];
    };
    const Consts& k = m.consts;
    const uint32_t used = helpers > 0u ? static_cast<uint32_t>(m.states.size()) : 1u;
    const bool cont = mp_is_continuous(job.pp.action_type);
    for (uint32_t t = 0; t < used; ++t) {
        const Workspace& ts = m.states[t];
        add_vec(out + fp.w_enc_off, ts.dWe.data(), ts.dWe.size());
        add_vec(out + fp.w_blk_off, ts.dWb.data(), ts.dWb.size());
        add_vec(out + fp.w_act_off, ts.dWh.data(), static_cast<size_t>(k.O) * k.H);
        add_vec(out + fp.w_crt_off, ts.dWh.data() + static_cast<size_t>(k.O) * k.H, k.H);
        add_vec(out + fp.b_enc_off, ts.dbe.data(), k.H);
        add_vec(out + fp.b_blk_off, ts.dbb.data(), k.H);
        if (k.L_loop > 1u) {
            add_vec(out + fp.b_loop_off, ts.dbb.data() + k.H, static_cast<size_t>(k.L_loop - 1u) * k.H);
            add_vec(out + fp.g_loop_off, ts.dgb.data(), static_cast<size_t>(k.L_loop) * k.H);
        }
        add_vec(out + fp.b_act_off, ts.dbh.data(), k.O);
        out[fp.b_crt_off] += ts.dbh[k.O];
        if (cont)
            for (uint32_t d = 0; d < job.pp.action_branches; ++d) out[fp.log_std_off + d] += ts.dls[d];
        for (uint32_t q = 0; q < kMetrics; ++q) out[fp.padded_params + q] += ts.met[q];
    }
}
