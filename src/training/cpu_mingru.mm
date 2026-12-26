#include "cpu_mingru.hpp"
#include "sme2_gemm.hpp"

#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace mp {
namespace {

constexpr uint32_t kMaxLayers   = 8u;
constexpr uint32_t kH           = 32u;
constexpr uint32_t kH3          = 96u;
constexpr uint32_t kMetrics     = 5u;
constexpr uint32_t kLanes       = 4u;
constexpr float    kLn2         = 0.69314718056f;
constexpr float    kIllegal     = -1e30f;

constexpr float    kInitialShare  = 0.30f;
constexpr float    kInitialLag    = 0.48f;
constexpr float    kMinShare      = 0.02f;
constexpr float    kMaxShareSync  = 0.78f;
constexpr float    kMaxShareLag   = 0.88f;
constexpr double   kRateSmoothing = 0.25;
constexpr double   kInitialLead   = 150e-6;
constexpr double   kMinLead       = 40e-6;
constexpr double   kMaxLead       = 450e-6;
constexpr double   kLeadUp        = 25e-6;
constexpr double   kLeadDown      = 2.0e-6;
constexpr double   kIdleTolerance = 25e-6;
constexpr double   kLateLead      = 80e-6;
constexpr double   kGain          = 0.28;
constexpr float    kMaxStep       = 0.035f;
constexpr double   kStopTimeout   = 5.0;

double host_now() {
    static const double scale = [] {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        return static_cast<double>(tb.numer) / static_cast<double>(tb.denom) * 1e-9;
    }();
    return static_cast<double>(mach_absolute_time()) * scale;
}

void smooth(double& avg, double x) { avg = (avg == 0.0) ? x : avg + kRateSmoothing * (x - avg); }

inline float round_to_half(float x) { return static_cast<float>(static_cast<_Float16>(x)); }
inline float round_to_bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7F800000u) != 0x7F800000u) bits += 0x7FFFu + ((bits >> 16u) & 1u);
    bits &= 0xFFFF0000u;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}
inline float symlog(float x) { return std::copysign(std::log1p(std::fabs(x)), x); }
inline float symexp(float x) { return std::copysign(std::expm1(std::min(std::fabs(x), 20.0f)), x); }

inline void gemm(bool ta, bool tb, uint32_t M, uint32_t N, uint32_t K, const float* A, uint32_t lda, const float* B,
                 uint32_t ldb, float beta, float* C, uint32_t ldc) {
    cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, static_cast<int>(M),
                static_cast<int>(N), static_cast<int>(K), 1.0f, A, static_cast<int>(lda), B, static_cast<int>(ldb),
                beta, C, static_cast<int>(ldc));
}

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

template <int Steps>
inline float32x4_t recip4(float32x4_t x) {
    float32x4_t r = vrecpeq_f32(x);
    for (int i = 0; i < Steps; ++i) r = vmulq_f32(r, vrecpsq_f32(x, r));
    return r;
}

inline float32x4_t sigmoid4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    return recip4<2>(vaddq_f32(one, exp4_act(vnegq_f32(x))));
}

inline float32x4_t tanh4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t ax  = vabsq_f32(x);
    const float32x4_t e   = exp4_act(vmulq_n_f32(ax, -2.0f));
    const float32x4_t mag = vmulq_f32(vsubq_f32(one, e), recip4<2>(vaddq_f32(one, e)));
    return vbslq_f32(vdupq_n_u32(0x80000000u), x, mag);
}

inline float32x4_t log4(float32x4_t x) {
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const int32x4_t   bits = vreinterpretq_s32_f32(x);
    int32x4_t   e = vsubq_s32(vshrq_n_s32(bits, 23), vdupq_n_s32(127));
    float32x4_t m = vreinterpretq_f32_s32(vorrq_s32(vandq_s32(bits, vdupq_n_s32(0x007fffff)), vdupq_n_s32(0x3f800000)));
    const uint32x4_t big = vcgeq_f32(m, vdupq_n_f32(1.41421356f));
    m = vbslq_f32(big, vmulq_n_f32(m, 0.5f), m);
    e = vsubq_s32(e, vreinterpretq_s32_u32(big));
    const float32x4_t s  = vmulq_f32(vsubq_f32(m, one), recip4<2>(vaddq_f32(m, one)));
    const float32x4_t s2 = vmulq_f32(s, s);
    float32x4_t p = vdupq_n_f32(1.0f / 9.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 7.0f), p, s2);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 5.0f), p, s2);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 3.0f), p, s2);
    p = vfmaq_f32(one, p, s2);
    return vfmaq_f32(vmulq_f32(vaddq_f32(s, s), p), vcvtq_f32_s32(e), vdupq_n_f32(kLn2));
}

inline float32x4_t round_half4(float32x4_t x) {
    return vcvt_f32_f16(vcvt_f16_f32(x));
}

inline float32x4_t round_bf16_4(float32x4_t x) {
    const uint32x4_t bits = vreinterpretq_u32_f32(x);
    const uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFFu), vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1u)));
    return vreinterpretq_f32_u32(vandq_u32(vaddq_u32(bits, bias), vdupq_n_u32(0xFFFF0000u)));
}

inline float32x4_t round_act4(float32x4_t x, bool bf16) {
    return bf16 ? round_bf16_4(x) : round_half4(x);
}

inline float32x4_t grad_act4(float32x4_t x, bool bf16) {
    if (bf16) return round_bf16_4(x);
    return round_half4(vminnmq_f32(vmaxnmq_f32(x, vdupq_n_f32(-1024.0f)), vdupq_n_f32(1024.0f)));
}

inline uint32x4_t lanes_below(uint32_t r, uint32_t n) {
    const uint32x4_t lane = {0u, 1u, 2u, 3u};
    return vcltq_u32(vaddq_u32(vdupq_n_u32(r), lane), vdupq_n_u32(n));
}

inline uint32x4_t legal4(const uint8_t* m) {
    uint32_t bits;
    std::memcpy(&bits, m, sizeof(bits));
    const uint32x4_t w = vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(bits))));
    return vtstq_u32(w, w);
}

inline float sum_first(const float* x, uint32_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 4u <= n; i += 4u) acc = vaddq_f32(acc, vld1q_f32(x + i));
    float t = vaddvq_f32(acc);
    for (; i < n; ++i) t += x[i];
    return t;
}

inline void store_act4_u16(uint16_t* dst, float32x4_t x, bool bf16) {
    if (bf16) {
        const uint32x4_t bits = vreinterpretq_u32_f32(x);
        const uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFFu), vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1u)));
        vst1_u16(dst, vshrn_n_u32(vaddq_u32(bits, bias), 16));
    } else {
        vst1_f16(reinterpret_cast<float16_t*>(dst), vcvt_f16_f32(x));
    }
}

struct Consts {
    uint32_t K = 0, L = 0, O = 0, C_bins = 1, O1 = 0;
    bool     bf16     = false;
    bool     hl_gauss = false;
    bool     rms_norm = false;
    bool     use_sme2 = false;
    std::vector<float>    We;
    std::vector<float>    Wb[kMaxLayers];
    std::vector<float>    Wh;
    std::vector<float>    be;
    std::vector<float>    bb[kMaxLayers];
    std::vector<float>    bh;
    std::vector<uint16_t> We_pack;
    std::vector<uint16_t> Wb_pack[kMaxLayers];
    std::vector<uint16_t> Wbt_pack[kMaxLayers];
    std::vector<uint16_t> We_T_16;
    std::vector<uint16_t> Wb_T_16[kMaxLayers];
    std::vector<uint16_t> Wb_16[kMaxLayers];
    std::vector<uint16_t> w_tmp;

    void load(const CpuMinGruJob& j) {
        K        = j.obs_dim_pad;
        L        = j.num_layers;
        O        = j.pp.actor_out_dim;
        hl_gauss = j.pp.hl_gauss != 0u;
        rms_norm = j.rms_norm != 0u;
        C_bins   = hl_gauss ? HL_GAUSS_BINS : 1u;
        O1       = O + C_bins;
        bf16     = j.use_bf16 != 0u;
        use_sme2 = (K % 2u == 0u) && (bf16 ? sme2::available_bf16() : sme2::available_f16());
        const float* w = j.weights;

        if (use_sme2) {
            auto to_u16 = [this](const float* src, size_t n) {
                w_tmp.resize(n);
                if (bf16) sme2::f32_to_bf16_bits(src, w_tmp.data(), n);
                else      sme2::f32_to_f16_bits(src, w_tmp.data(), n);
            };
            const bool need_neon_fallback = (!bf16) && (sme2::default_sme2_tickets() < 16);
            to_u16(w + j.w_enc_off, static_cast<size_t>(kH) * K);
            We_pack.resize(sme2::packed_u16_size(kH, K));
            sme2::pack_rows_u16(w_tmp.data(), kH, K, We_pack.data());
            if (need_neon_fallback) {
                We_T_16.resize(static_cast<size_t>(K) * kH);
                sme2::transpose_rm_u16(w_tmp.data(), kH, K, We_T_16.data());
            }

            for (uint32_t l = 0; l < L; ++l) {
                to_u16(w + j.w_blk_off[l], static_cast<size_t>(kH3) * kH);
                Wb_pack[l].resize(sme2::packed_u16_size(kH3, kH));
                Wbt_pack[l].resize(sme2::packed_u16_size(kH, kH3));
                sme2::pack_rows_u16(w_tmp.data(), kH3, kH, Wb_pack[l].data());
                sme2::pack_transposed_u16(w_tmp.data(), kH3, kH, Wbt_pack[l].data());
                if (need_neon_fallback) {
                    Wb_16[l] = w_tmp;
                    Wb_T_16[l].resize(static_cast<size_t>(kH) * kH3);
                    sme2::transpose_rm_u16(w_tmp.data(), kH3, kH, Wb_T_16[l].data());
                }
                bb[l].assign(w + j.b_blk_off[l], w + j.b_blk_off[l] + kH3);
            }
            be.assign(w + j.b_enc_off, w + j.b_enc_off + kH);
        } else {
            auto load_rounded = [this](std::vector<float>& dst, const float* src, size_t n) {
                dst.resize(n);
                size_t i = 0;
                for (; i + 4u <= n; i += 4u) vst1q_f32(dst.data() + i, round_act4(vld1q_f32(src + i), bf16));
                for (; i < n; ++i) dst[i] = bf16 ? round_to_bf16(src[i]) : round_to_half(src[i]);
            };

            load_rounded(We, w + j.w_enc_off, static_cast<size_t>(kH) * K);
            be.assign(w + j.b_enc_off, w + j.b_enc_off + kH);

            for (uint32_t l = 0; l < L; ++l) {
                load_rounded(Wb[l], w + j.w_blk_off[l], static_cast<size_t>(kH3) * kH);
                bb[l].assign(w + j.b_blk_off[l], w + j.b_blk_off[l] + kH3);
            }
        }

        Wh.resize(static_cast<size_t>(O1) * kH);
        for (uint32_t i = 0; i < O * kH; i += 4u) vst1q_f32(Wh.data() + i, round_act4(vld1q_f32(w + j.w_act_off + i), bf16));
        for (uint32_t i = 0; i < C_bins * kH; i += 4u) {
            vst1q_f32(Wh.data() + static_cast<size_t>(O) * kH + i, round_act4(vld1q_f32(w + j.w_crt_off + i), bf16));
        }

        bh.resize(O1);
        for (uint32_t a = 0; a < O; ++a) bh[a] = w[j.b_act_off + a];
        for (uint32_t c = 0; c < C_bins; ++c) bh[O + c] = w[j.b_crt_off + c];
    }
};

struct Workspace {
    std::vector<float>    X;                        // [R, K] (fallback path)
    std::vector<uint16_t> X16;                      // [R, K] (SME2 native 16-bit path)
    std::vector<uint16_t> LayerIn16[kMaxLayers];    // [R, 32]
    std::vector<uint16_t> dGates16;                 // [R, 96]
    std::vector<uint16_t> dCur16;                   // [R, 32]
    std::vector<uint16_t> Apack;                    // scratch packed A for SME2 NT/NN
    std::vector<float>    EncU, EncDSiLU;           // [R, 32]
    std::vector<float>    LayerIn[kMaxLayers + 1];  // [R, 32]
    std::vector<float>    Gates[kMaxLayers];        // [R, 96] post-activation (z, ht, g)
    std::vector<float>    MgOut[kMaxLayers];        // [R, 32]
    std::vector<float>    H0[kMaxLayers];           // [S, 32]
    std::vector<float>    dGates;                   // [R, 96]
    std::vector<float>    dCur, dSkip;              // [R, 32]
    std::vector<float>    HT, dHT;                  // [O1, R4]
    std::vector<float>    val_pred;                 // [R4] (HL-Gauss expected raw value)
    std::vector<float>    dones, rew, next_nonterm; // [R]
    std::vector<float>    adv, old_lp, old_v, ret;  // [R4]
    std::vector<float>    rho_bar, ret_raw;         // [R4] (IMPALA V-Trace 1-lag truncation)
    std::vector<int32_t>  act;                      // [branches, R4]
    std::vector<uint8_t>  legal;                    // [O, R4]

    std::vector<float>    dWe;
    std::vector<float>    dWb[kMaxLayers];
    std::vector<float>    dWh;
    std::vector<float>    dbe;
    std::vector<float>    dbb[kMaxLayers];
    std::vector<float>    dbh;
    std::vector<float>    met;

    void reset(const Consts& k, uint32_t T, uint32_t max_seqs, uint32_t branches) {
        const uint32_t R_u32 = T * max_seqs;
        const size_t   R     = static_cast<size_t>(R_u32);
        const size_t   R4    = (R + kLanes - 1u) & ~static_cast<size_t>(kLanes - 1u);
        if (k.use_sme2) {
            X16.resize(R * k.K);
            for (uint32_t l = 0; l < k.L; ++l) LayerIn16[l].resize(R * kH);
            dGates16.resize(R * kH3);
            dCur16.resize(R * kH);
            const uint32_t max_k = std::max({k.K, kH, kH3});
            Apack.resize(sme2::packed_u16_size(R_u32, max_k));
        } else {
            X.resize(R * k.K);
            dGates.resize(R * kH3);
        }
        EncU.resize(R * kH);
        EncDSiLU.resize(R * kH);
        for (uint32_t l = 0; l <= k.L; ++l) LayerIn[l].resize(R * kH);
        for (uint32_t l = 0; l < k.L; ++l) {
            Gates[l].resize(R * kH3);
            MgOut[l].resize(R * kH);
            H0[l].resize(static_cast<size_t>(max_seqs) * kH);
        }
        dCur.resize(R * kH);
        dSkip.resize(R * kH);
        HT.resize(k.O1 * R4);
        dHT.resize(k.O1 * R4);
        if (k.hl_gauss) val_pred.resize(R4);
        dones.resize(R);
        rew.resize(R);
        next_nonterm.resize(R);
        adv.resize(R4);
        old_lp.resize(R4);
        old_v.resize(R4);
        ret.resize(R4);
        rho_bar.resize(R4);
        ret_raw.resize(R4);
        act.resize(branches * R4);
        legal.resize(k.O * R4);

        dWe.assign(static_cast<size_t>(kH) * k.K, 0.0f);
        for (uint32_t l = 0; l < k.L; ++l) {
            dWb[l].assign(static_cast<size_t>(kH3) * kH, 0.0f);
            dbb[l].assign(kH3, 0.0f);
        }
        dWh.assign(static_cast<size_t>(k.O1) * kH, 0.0f);
        dbe.assign(kH, 0.0f);
        dbh.assign(k.O1, 0.0f);
        met.assign(kMetrics, 0.0f);
    }
};

void gather_sequences(const CpuMinGruJob& j, const Consts& k, Workspace& ts, uint32_t s0, uint32_t S, bool pack_for_sme2) {
    const uint32_t T        = j.T;
    const uint32_t K        = k.K;
    const uint32_t O        = k.O;
    const uint32_t K_br     = j.pp.action_branches;
    const uint32_t R        = T * S;
    const uint32_t R4       = (R + kLanes - 1u) & ~(kLanes - 1u);
    const bool     use_rms  = j.use_obs_rms != 0u;
    const bool     masked   = j.pp.use_action_mask != 0u;
    const bool     sl       = (!k.hl_gauss) && (j.pp.use_symlog != 0u);
    const bool     recomp   = j.gae_recompute != 0u;
    const bool     clamp_r  = j.clamp_rewards != 0u;
    const bool     norm_adv = (j.pp.normalize_adv != 0u) && (j.metrics != nullptr);
    const float    adv_mean = norm_adv ? j.metrics->adv_mean    : 0.0f;
    const float    adv_istd = norm_adv ? j.metrics->adv_inv_std : 1.0f;

    uint32_t env_ids[64];
    for (uint32_t s = 0; s < S; ++s) {
        const uint32_t seq = s0 + s;
        env_ids[s] = (j.contiguous != 0u) ? seq : j.perm[j.mb_offset + seq];
    }

    for (uint32_t l = 0; l < k.L; ++l) {
        for (uint32_t s = 0; s < S; ++s) {
            const uint16_t* src_u16 = j.h0_saved + (static_cast<size_t>(l) * j.B_total + env_ids[s]) * kH;
            float* dst_h = ts.H0[l].data() + static_cast<size_t>(s) * kH;
            if (k.bf16) {
                for (uint32_t c = 0; c < kH; c += 4u) {
                    const uint16x4_t b16 = vld1_u16(src_u16 + c);
                    vst1q_f32(dst_h + c, vreinterpretq_f32_u32(vshll_n_u16(b16, 16)));
                }
            } else {
                const float16_t* src_h = reinterpret_cast<const float16_t*>(src_u16);
                for (uint32_t c = 0; c < kH; c += 4u) vst1q_f32(dst_h + c, vcvt_f32_f16(vld1_f16(src_h + c)));
            }
        }
    }

    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < S; ++s) {
            const uint32_t r     = t * S + s;
            const uint32_t src_b = env_ids[s];
            const size_t   src   = static_cast<size_t>(t) * j.B_total + src_b;

            const uint16_t* o_u16 = j.obs + src * K;
            if (k.use_sme2) {
                uint16_t* x16 = ts.X16.data() + static_cast<size_t>(r) * K;
                if (!use_rms && !k.bf16) {
                    std::memcpy(x16, o_u16, static_cast<size_t>(K) * sizeof(uint16_t));
                } else {
                    const float16_t* o = reinterpret_cast<const float16_t*>(o_u16);
                    for (uint32_t c = 0; c < K; c += 4u) {
                        float32x4_t xf = vcvt_f32_f16(vld1_f16(o + c));
                        if (use_rms) {
                            float tmp[4];
                            vst1q_f32(tmp, xf);
                            for (uint32_t q = 0; q < 4u; ++q) {
                                const uint32_t d = c + q;
                                tmp[q] = (d < j.obs_dim)
                                    ? std::clamp((tmp[q] - j.rms_mean[d]) * j.rms_inv_std[d], -10.0f, 10.0f)
                                    : 0.0f;
                            }
                            xf = vld1q_f32(tmp);
                        }
                        store_act4_u16(x16 + c, xf, k.bf16);
                    }
                }
                if (pack_for_sme2 && ((R & 3u) == 0u) && ((K & 7u) == 0u) && ((r & 3u) == 3u)) {
                    sme2::pack4_stage_u32(reinterpret_cast<const uint32_t*>(ts.X16.data() + static_cast<size_t>(r - 3u) * K),
                                          r - 3u, K >> 1u, ts.Apack.data());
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
                    for (uint32_t d = 0; d < K; ++d) {
                        x[d] = (d < j.obs_dim) ? std::clamp((x[d] - j.rms_mean[d]) * j.rms_inv_std[d], -10.0f, 10.0f) : 0.0f;
                    }
                }
                if (k.bf16) {
                    for (uint32_t d = 0; d < K; d += 4u) vst1q_f32(x + d, round_bf16_4(vld1q_f32(x + d)));
                }
            }

            ts.dones[r]   = j.dones[src];
            ts.old_lp[r]  = j.old_logprobs[src];
            ts.old_v[r]   = sl ? symlog(j.old_values[src]) : j.old_values[src];
            if (recomp) {
                const float rw = j.rewards[src];
                ts.rew[r]          = clamp_r ? std::clamp(rw, -1.0f, 1.0f) : rw;
                ts.next_nonterm[r] = 1.0f - j.dones[src + j.B_total];
            } else {
                ts.adv[r]     = (j.advantages[src] - adv_mean) * adv_istd;
                ts.ret_raw[r] = j.returns[src];
                ts.ret[r]     = sl ? symlog(j.returns[src]) : j.returns[src];
            }

            const int32_t* act = static_cast<const int32_t*>(j.actions) + src * K_br;
            for (uint32_t br = 0; br < K_br; ++br) ts.act[static_cast<size_t>(br) * R4 + r] = act[br];
            if (masked) {
                const uint8_t* m = j.masks + src * O;
                for (uint32_t a = 0; a < O; ++a) ts.legal[static_cast<size_t>(a) * R4 + r] = m[a];
            }
        }
    }

    for (uint32_t r = R; r < R4; ++r) {
        ts.adv[r] = ts.old_lp[r] = ts.old_v[r] = ts.ret[r] = ts.ret_raw[r] = 0.0f;
        for (uint32_t br = 0; br < K_br; ++br) ts.act[static_cast<size_t>(br) * R4 + r] = 0;
        if (masked) {
            for (uint32_t a = 0; a < O; ++a) ts.legal[static_cast<size_t>(a) * R4 + r] = 1u;
        }
    }
    if (k.use_sme2 && pack_for_sme2) {
        if (((R & 3u) == 0u) && ((K & 7u) == 0u)) sme2::zero_pack_tail_u32(R, K >> 1u, ts.Apack.data());
        else                                      sme2::pack_rows_u16(ts.X16.data(), R, K, ts.Apack.data());
    }
}

void bias_silu_h32(const float* __restrict u_raw, float* __restrict out_x, uint16_t* __restrict out_x16,
                   uint16_t* __restrict out_x_pack, float* __restrict out_d, const float* __restrict bias,
                   uint32_t rows, bool bf16) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const bool inline_pack = (out_x16 != nullptr) && (out_x_pack != nullptr) && ((rows & 3u) == 0u);
    float32x4_t b[8];
    for (uint32_t q = 0; q < 8u; ++q) b[q] = vld1q_f32(bias + q * 4u);
    for (uint32_t r = 0; r < rows; ++r) {
        const size_t off = static_cast<size_t>(r) * kH;
        for (uint32_t q = 0; q < 8u; ++q) {
            const float32x4_t raw   = vld1q_f32(u_raw + off + q * 4u);
            const float32x4_t u_fwd = vaddq_f32(raw, b[q]);
            const float32x4_t s_fwd = recip4<2>(vaddq_f32(one, exp4_act(vnegq_f32(u_fwd))));
            const float32x4_t act   = vmulq_f32(u_fwd, s_fwd);
            vst1q_f32(out_x + off + q * 4u, round_act4(act, bf16));
            if (out_x16 != nullptr) store_act4_u16(out_x16 + off + q * 4u, act, bf16);
            const float32x4_t u_bwd = vaddq_f32(round_act4(raw, bf16), b[q]);
            const float32x4_t e_bwd = exp4_act(vnegq_f32(u_bwd));
            const float32x4_t s_bwd = recip4<2>(vaddq_f32(one, e_bwd));
            vst1q_f32(out_d + off + q * 4u, vmulq_f32(s_bwd, vfmaq_f32(one, u_bwd, vmulq_f32(e_bwd, s_bwd))));
        }
        if (inline_pack && ((r & 3u) == 3u)) {
            sme2::pack4_stage_u32(reinterpret_cast<const uint32_t*>(out_x16 + static_cast<size_t>(r - 3u) * kH),
                                  r - 3u, kH >> 1u, out_x_pack);
        }
    }
    if (out_x16 != nullptr && out_x_pack != nullptr) {
        if (inline_pack) sme2::zero_pack_tail_u32(rows, kH >> 1u, out_x_pack);
        else             sme2::pack_rows_u16(out_x16, rows, kH, out_x_pack);
    }
}

// Linear-streaming recurrent MinGRU + highway forward scan across T steps for S sequences (<= 64); keeps all S
// recurrent states (<= 8 KB) hot on L1 stack so r = t*S + s streams monotonically through L1/L2 cache.
void mingru_fwd_scan_h32(float* __restrict gates, const float* __restrict x_in, const float* __restrict h0,
                         const float* __restrict dones, const float* __restrict b_blk, float* __restrict mg_out,
                         float* __restrict x_out, uint16_t* __restrict x_out16, uint16_t* __restrict x_out_pack,
                         uint32_t T, uint32_t S, bool bf16, bool rms_norm) {
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const uint32_t    R    = T * S;
    const bool inline_pack = (x_out16 != nullptr) && (x_out_pack != nullptr) && ((R & 3u) == 0u);
    float32x4_t bz[8], bh[8], bg[8];
    for (uint32_t q = 0; q < 8u; ++q) {
        bz[q] = vld1q_f32(b_blk + q * 4u);
        bh[q] = vld1q_f32(b_blk + kH + q * 4u);
        bg[q] = vld1q_f32(b_blk + 2u * kH + q * 4u);
    }

    alignas(16) float h_buf[64u * kH];
    std::memcpy(h_buf, h0, static_cast<size_t>(S) * kH * sizeof(float));

    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < S; ++s) {
            const uint32_t r   = t * S + s;
            const size_t   r32 = static_cast<size_t>(r) * kH;
            const size_t   r96 = static_cast<size_t>(r) * kH3;
            float*         hs  = h_buf + static_cast<size_t>(s) * kH;
            const bool     rst = (dones[r] != 0.0f);
            if (rms_norm) {
                float32x4_t u_vec[8];
                float32x4_t ss4 = zero;
                for (uint32_t q = 0; q < 8u; ++q) {
                    const uint32_t    c      = q * 4u;
                    const float32x4_t h_prev = rst ? zero : vld1q_f32(hs + c);
                    const float32x4_t pz     = round_act4(vld1q_f32(gates + r96 + c), bf16);
                    const float32x4_t ph     = round_act4(vld1q_f32(gates + r96 + kH + c), bf16);
                    const float32x4_t pg     = round_act4(vld1q_f32(gates + r96 + 2u * kH + c), bf16);

                    const float32x4_t z  = sigmoid4(vaddq_f32(pz, bz[q]));
                    const float32x4_t ht = tanh4(vaddq_f32(ph, bh[q]));
                    const float32x4_t g  = sigmoid4(vaddq_f32(pg, bg[q]));

                    const float32x4_t h_new = vfmaq_f32(vmulq_f32(z, ht), vsubq_f32(one, z), h_prev);
                    const float32x4_t g_q   = round_act4(g, bf16);
                    const float32x4_t h_q   = round_act4(h_new, bf16);
                    vst1q_f32(hs + c, h_q);  // Match rollout's half-precision carry at every step.
                    const float32x4_t x_old = vld1q_f32(x_in + r32 + c);
                    const float32x4_t u_q   = vfmaq_f32(vmulq_f32(vsubq_f32(one, g_q), x_old), g_q, h_q);
                    u_vec[q] = u_q;
                    ss4      = vfmaq_f32(ss4, u_q, u_q);

                    vst1q_f32(gates + r96 + c, round_act4(z, bf16));
                    vst1q_f32(gates + r96 + kH + c, round_act4(ht, bf16));
                    vst1q_f32(gates + r96 + 2u * kH + c, g_q);
                    vst1q_f32(mg_out + r32 + c, h_q);
                }
                const float inv_rms = 1.0f / std::sqrt(vaddvq_f32(ss4) * (1.0f / 32.0f) + 1e-5f);
                const float32x4_t r_vec = vdupq_n_f32(inv_rms);
                for (uint32_t q = 0; q < 8u; ++q) {
                    const uint32_t    c     = q * 4u;
                    const float32x4_t x_raw = vmulq_f32(u_vec[q], r_vec);
                    vst1q_f32(x_out + r32 + c, round_act4(x_raw, bf16));
                    if (x_out16 != nullptr) store_act4_u16(x_out16 + r32 + c, x_raw, bf16);
                }
            } else {
                for (uint32_t q = 0; q < 8u; ++q) {
                    const uint32_t    c      = q * 4u;
                    const float32x4_t h_prev = rst ? zero : vld1q_f32(hs + c);
                    const float32x4_t pz     = round_act4(vld1q_f32(gates + r96 + c), bf16);
                    const float32x4_t ph     = round_act4(vld1q_f32(gates + r96 + kH + c), bf16);
                    const float32x4_t pg     = round_act4(vld1q_f32(gates + r96 + 2u * kH + c), bf16);

                    const float32x4_t z  = sigmoid4(vaddq_f32(pz, bz[q]));
                    const float32x4_t ht = tanh4(vaddq_f32(ph, bh[q]));
                    const float32x4_t g  = sigmoid4(vaddq_f32(pg, bg[q]));

                    const float32x4_t h_new = vfmaq_f32(vmulq_f32(vsubq_f32(one, z), h_prev), z, ht);
                    vst1q_f32(hs + c, h_new);
                    const float32x4_t x_old = vld1q_f32(x_in + r32 + c);
                    const float32x4_t x_raw = vfmaq_f32(vmulq_f32(vsubq_f32(one, g), x_old), g, h_new);
                    const float32x4_t x_new = round_act4(x_raw, bf16);

                    vst1q_f32(gates + r96 + c, round_act4(z, bf16));
                    vst1q_f32(gates + r96 + kH + c, round_act4(ht, bf16));
                    vst1q_f32(gates + r96 + 2u * kH + c, round_act4(g, bf16));
                    vst1q_f32(mg_out + r32 + c, round_act4(h_new, bf16));
                    vst1q_f32(x_out + r32 + c, x_new);
                    if (x_out16 != nullptr) store_act4_u16(x_out16 + r32 + c, x_raw, bf16);
                }
            }
            if (inline_pack && ((r & 3u) == 3u)) {
                sme2::pack4_stage_u32(reinterpret_cast<const uint32_t*>(x_out16 + static_cast<size_t>(r - 3u) * kH),
                                      r - 3u, kH >> 1u, x_out_pack);
            }
        }
    }
    if (x_out16 != nullptr && x_out_pack != nullptr) {
        if (inline_pack) sme2::zero_pack_tail_u32(R, kH >> 1u, x_out_pack);
        else             sme2::pack_rows_u16(x_out16, R, kH, x_out_pack);
    }
}

// Transcendental-free linear-streaming MinGRU + highway backward scan; keeps dh_carry[S][32] (<= 8 KB) in L1 stack.
void mingru_bwd_scan_h32(const float* __restrict dy_in, const float* __restrict x_in, const float* __restrict mg_out,
                         const float* __restrict gates, const float* __restrict h0, const float* __restrict dones,
                         float* __restrict d_gates, uint16_t* __restrict d_gates16, uint16_t* __restrict d_gates_pack,
                         float* __restrict d_skip, float* __restrict dbb, uint32_t T, uint32_t S, bool bf16,
                         bool rms_norm) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const uint32_t    R   = T * S;
    const bool inline_pack = (d_gates16 != nullptr) && (d_gates_pack != nullptr) && ((R & 3u) == 0u);
    float32x4_t bz_acc[8], bh_acc[8], bg_acc[8];
    for (uint32_t q = 0; q < 8u; ++q) {
        bz_acc[q] = vld1q_f32(dbb + q * 4u);
        bh_acc[q] = vld1q_f32(dbb + kH + q * 4u);
        bg_acc[q] = vld1q_f32(dbb + 2u * kH + q * 4u);
    }

    alignas(16) float dh_buf[64u * kH] = {};

    for (int ti = static_cast<int>(T) - 1; ti >= 0; --ti) {
        const uint32_t t = static_cast<uint32_t>(ti);
        for (int si = static_cast<int>(S) - 1; si >= 0; --si) {
            const uint32_t    s    = static_cast<uint32_t>(si);
            const uint32_t    r    = t * S + s;
            const size_t      r32  = static_cast<size_t>(r) * kH;
            const size_t      r96  = static_cast<size_t>(r) * kH3;
            const float32x4_t keep = vdupq_n_f32((dones[r] != 0.0f) ? 0.0f : 1.0f);
            const float*      hp   = (t == 0u) ? (h0 + static_cast<size_t>(s) * kH)
                                               : (mg_out + static_cast<size_t>(r - S) * kH);
            float*            dhc  = dh_buf + static_cast<size_t>(s) * kH;

            float32x4_t dy_vec[8];
            for (uint32_t q = 0; q < 8u; ++q) {
                dy_vec[q] = round_act4(vld1q_f32(dy_in + r32 + q * 4u), bf16);
            }
            if (rms_norm) {
                float32x4_t u_vec[8];
                float32x4_t ss4 = vdupq_n_f32(0.0f);
                for (uint32_t q = 0; q < 8u; ++q) {
                    const uint32_t    c    = q * 4u;
                    const float32x4_t x_t  = vld1q_f32(x_in + r32 + c);
                    const float32x4_t fx_t = vld1q_f32(mg_out + r32 + c);
                    const float32x4_t g    = vld1q_f32(gates + r96 + 2u * kH + c);
                    const float32x4_t u_q  = vfmaq_f32(vmulq_f32(vsubq_f32(one, g), x_t), g, fx_t);
                    u_vec[q] = u_q;
                    ss4      = vfmaq_f32(ss4, u_q, u_q);
                }
                const float       inv_rms = 1.0f / std::sqrt(vaddvq_f32(ss4) * (1.0f / 32.0f) + 1e-5f);
                const float32x4_t r_vec   = vdupq_n_f32(inv_rms);
                float32x4_t       ds4     = vdupq_n_f32(0.0f);
                for (uint32_t q = 0; q < 8u; ++q) {
                    u_vec[q] = vmulq_f32(u_vec[q], r_vec);
                    ds4      = vfmaq_f32(ds4, dy_vec[q], u_vec[q]);
                }
                const float32x4_t coeff = vdupq_n_f32(vaddvq_f32(ds4) * (1.0f / 32.0f));
                for (uint32_t q = 0; q < 8u; ++q) {
                    dy_vec[q] = vmulq_f32(r_vec, vfmsq_f32(dy_vec[q], u_vec[q], coeff));
                }
            }

            for (uint32_t q = 0; q < 8u; ++q) {
                const uint32_t    c    = q * 4u;
                const float32x4_t dy   = dy_vec[q];
                const float32x4_t x_t  = vld1q_f32(x_in + r32 + c);
                const float32x4_t fx_t = vld1q_f32(mg_out + r32 + c);
                const float32x4_t h_in = vmulq_f32(vld1q_f32(hp + c), keep);
                const float32x4_t z    = vld1q_f32(gates + r96 + c);
                const float32x4_t ht   = vld1q_f32(gates + r96 + kH + c);
                const float32x4_t g    = vld1q_f32(gates + r96 + 2u * kH + c);

                const float32x4_t om_g = vsubq_f32(one, g);
                const float32x4_t om_z = vsubq_f32(one, z);
                vst1q_f32(d_skip + r32 + c, round_act4(vmulq_f32(dy, om_g), bf16));

                const float32x4_t dh  = vfmaq_f32(vld1q_f32(dhc + c), dy, g);
                const float32x4_t dgl = vmulq_f32(vmulq_f32(dy, vsubq_f32(fx_t, x_t)), vmulq_f32(g, om_g));
                const float32x4_t dzl = vmulq_f32(vmulq_f32(dh, vsubq_f32(ht, h_in)), vmulq_f32(z, om_z));
                const float32x4_t dhr = vmulq_f32(vmulq_f32(dh, z), vfmsq_f32(one, ht, ht));
                vst1q_f32(dhc + c, vmulq_f32(dh, vmulq_f32(om_z, keep)));

                bz_acc[q] = vaddq_f32(bz_acc[q], dzl);
                bh_acc[q] = vaddq_f32(bh_acc[q], dhr);
                bg_acc[q] = vaddq_f32(bg_acc[q], dgl);

                if (d_gates16 != nullptr) {
                    store_act4_u16(d_gates16 + r96 + c, dzl, bf16);
                    store_act4_u16(d_gates16 + r96 + kH + c, dhr, bf16);
                    store_act4_u16(d_gates16 + r96 + 2u * kH + c, dgl, bf16);
                } else {
                    vst1q_f32(d_gates + r96 + c, round_act4(dzl, bf16));
                    vst1q_f32(d_gates + r96 + kH + c, round_act4(dhr, bf16));
                    vst1q_f32(d_gates + r96 + 2u * kH + c, round_act4(dgl, bf16));
                }
            }
            if (inline_pack && ((r & 3u) == 0u)) {
                sme2::pack4_stage_u32(reinterpret_cast<const uint32_t*>(d_gates16 + static_cast<size_t>(r) * kH3),
                                      r, kH3 >> 1u, d_gates_pack);
            }
        }
    }
    if (d_gates16 != nullptr && d_gates_pack != nullptr) {
        if (inline_pack) sme2::zero_pack_tail_u32(R, kH3 >> 1u, d_gates_pack);
        else             sme2::pack_rows_u16(d_gates16, R, kH3, d_gates_pack);
    }

    for (uint32_t q = 0; q < 8u; ++q) {
        vst1q_f32(dbb + q * 4u, bz_acc[q]);
        vst1q_f32(dbb + kH + q * 4u, bh_acc[q]);
        vst1q_f32(dbb + 2u * kH + q * 4u, bg_acc[q]);
    }
}

void mul_colsum_h32(float* __restrict g, uint16_t* __restrict out_g16, const float* __restrict d,
                    float* __restrict acc, uint32_t rows, bool bf16) {
    float32x4_t sum[8];
    for (uint32_t q = 0; q < 8u; ++q) sum[q] = vld1q_f32(acc + q * 4u);
    for (uint32_t r = 0; r < rows; ++r) {
        const size_t off = static_cast<size_t>(r) * kH;
        float*       gr  = g + off;
        const float* dr  = d + off;
        for (uint32_t q = 0; q < 8u; ++q) {
            const float32x4_t prod = vmulq_f32(vld1q_f32(gr + q * 4u), vld1q_f32(dr + q * 4u));
            const float32x4_t v    = round_act4(prod, bf16);
            if (out_g16 != nullptr) store_act4_u16(out_g16 + off + q * 4u, prod, bf16);
            else                    vst1q_f32(gr + q * 4u, v);
            sum[q] = vaddq_f32(sum[q], v);
        }
    }
    for (uint32_t q = 0; q < 8u; ++q) vst1q_f32(acc + q * 4u, sum[q]);
}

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

void compute_hl_gauss_values(const Consts& k, Workspace& ts, uint32_t R, uint32_t R4) {
    const float* crt = ts.HT.data() + static_cast<size_t>(k.O) * R4;
    for (uint32_t r = 0; r < R4; r += kLanes) {
        float32x4_t max_z = vdupq_n_f32(-1e30f);
        for (uint32_t b = 0; b < HL_GAUSS_BINS; ++b) {
            max_z = vmaxq_f32(max_z, vld1q_f32(crt + static_cast<size_t>(b) * R4 + r));
        }
        float32x4_t sum_e  = vdupq_n_f32(0.0f);
        float32x4_t sum_ec = vdupq_n_f32(0.0f);
        for (uint32_t b = 0; b < HL_GAUSS_BINS; ++b) {
            const float32x4_t ev  = exp4(vsubq_f32(vld1q_f32(crt + static_cast<size_t>(b) * R4 + r), max_z));
            const float       ctr = HL_V_MIN + (static_cast<float>(b) + 0.5f) * HL_DELTA;
            sum_e  = vaddq_f32(sum_e, ev);
            sum_ec = vfmaq_n_f32(sum_ec, ev, ctr);
        }
        alignas(16) float se[4], sec[4];
        vst1q_f32(se, sum_e);
        vst1q_f32(sec, sum_ec);
        for (uint32_t q = 0; q < kLanes; ++q) {
            ts.val_pred[r + q] = (r + q < R) ? (sec[q] / std::max(se[q], 1e-20f)) : 0.0f;
        }
    }
}

// IMPALA V-Trace truncated importance weights rho_bar = c_bar = min(1, pi(a|s)/mu(a|s)) for 1-lagged CPU share.
void compute_vtrace_ratios_discrete(const CpuMinGruJob& j, Workspace& ts, uint32_t R4) {
    constexpr uint32_t kMaxHead = 16u;
    const uint32_t     K_br     = j.pp.action_branches;
    const bool         masked   = j.pp.use_action_mask != 0u;
    const float32x4_t  zero = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f), illegal = vdupq_n_f32(kIllegal);
    const uint32x4_t   all = vdupq_n_u32(~0u);
    uint32x4_t ok[kMaxHead];
    for (uint32_t r = 0; r < R4; r += kLanes) {
        float32x4_t new_lp = zero;
        uint32_t off = 0;
        for (uint32_t br = 0; br < K_br; ++br) {
            const uint32_t bs = j.pp.branch_sizes[br];
            const float*   lg = ts.HT.data() + static_cast<size_t>(off) * R4 + r;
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
                sum_e = vaddq_f32(sum_e,
                                  vbslq_f32(ok[off + a], exp4(vsubq_f32(vld1q_f32(lg + static_cast<size_t>(a) * R4), max_l)), zero));
            }
            const float32x4_t lse    = vaddq_f32(max_l, log4(sum_e));
            const int32x4_t   chosen = vld1q_s32(ts.act.data() + static_cast<size_t>(br) * R4 + r);
            for (uint32_t a = 0; a < bs; ++a) {
                const float32x4_t l   = vsubq_f32(vld1q_f32(lg + static_cast<size_t>(a) * R4), lse);
                const float32x4_t lpa = vbslq_f32(ok[off + a], l, illegal);
                new_lp = vaddq_f32(new_lp,
                                   vbslq_f32(vceqq_s32(chosen, vdupq_n_s32(static_cast<int32_t>(a))), lpa, zero));
            }
            off += bs;
        }
        const float32x4_t log_ratio = vsubq_f32(new_lp, vld1q_f32(ts.old_lp.data() + r));
        const float32x4_t ratio     = exp4(vminq_f32(vmaxq_f32(log_ratio, vdupq_n_f32(-20.0f)), vdupq_n_f32(20.0f)));
        vst1q_f32(ts.rho_bar.data() + r, vminq_f32(one, ratio));
    }
}

void apply_vtrace_ret_chunk(const CpuMinGruJob& j, const Consts& k, Workspace& ts, uint32_t R, uint32_t R4) {
    const float* val = k.hl_gauss ? ts.val_pred.data() : (ts.HT.data() + static_cast<size_t>(k.O) * R4);
    const bool   sl  = (!k.hl_gauss) && (j.pp.use_symlog != 0u);
    for (uint32_t r = 0; r < R; ++r) {
        const float v_raw  = sl ? symexp(val[r]) : val[r];
        const float vt_raw = v_raw + ts.rho_bar[r] * (ts.ret_raw[r] - v_raw);
        ts.ret[r] = sl ? symlog(vt_raw) : vt_raw;
    }
}

void compute_gae_chunk(const CpuMinGruJob& j, const Consts& k, Workspace& ts, uint32_t T, uint32_t S, uint32_t R4) {
    const float* val    = k.hl_gauss ? ts.val_pred.data() : (ts.HT.data() + static_cast<size_t>(k.O) * R4);
    const bool   sl     = (!k.hl_gauss) && (j.pp.use_symlog != 0u);
    const bool   vtrace = j.vtrace_lag != 0u;
    for (uint32_t s = 0; s < S; ++s) {
        const uint32_t last = (T - 1u) * S + s;
        ts.adv[last] = 0.0f;
        ts.ret[last] = sl ? symlog(val[last]) : val[last];
        if (vtrace) {
            float dv = 0.0f;
            for (int ti = static_cast<int>(T) - 2; ti >= 0; --ti) {
                const uint32_t r     = static_cast<uint32_t>(ti) * S + s;
                const float    nt    = ts.next_nonterm[r];
                const float    vc    = val[r];
                const float    vn    = val[r + S];
                const float    delta = ts.rew[r] + j.gamma * vn * nt - vc;
                const float    rho   = ts.rho_bar[r];
                const float    trace = j.gamma * j.gae_lambda * nt * dv;
                dv        = rho * delta + rho * trace;
                ts.adv[r] = delta + trace;
                const float ret_raw = vc + dv;
                ts.ret[r] = sl ? symlog(ret_raw) : ret_raw;
            }
        } else {
            float gae = 0.0f;
            for (int ti = static_cast<int>(T) - 2; ti >= 0; --ti) {
                const uint32_t r  = static_cast<uint32_t>(ti) * S + s;
                const float    nt = ts.next_nonterm[r];
                const float    vc = val[r];
                const float    vn = val[r + S];
                const float    delta = ts.rew[r] + j.gamma * vn * nt - vc;
                gae = delta + j.gamma * j.gae_lambda * nt * gae;
                ts.adv[r] = gae;
                const float ret_raw = gae + vc;
                ts.ret[r] = sl ? symlog(ret_raw) : ret_raw;
            }
        }
    }
}

void value_loss(const CpuMinGruJob& j, const Consts& k, Workspace& ts, uint32_t R, uint32_t R4) {
    const float       vc_raw = (j.pp.vf_clip_coef > 0.0f) ? j.pp.vf_clip_coef : j.pp.clip_coef;
    const float32x4_t zero   = vdupq_n_f32(0.0f), half_v = vdupq_n_f32(0.5f);
    const float32x4_t clip   = vdupq_n_f32(vc_raw), nclip = vdupq_n_f32(-vc_raw);
    const float32x4_t vf_g   = vdupq_n_f32(j.pp.vf_coef * j.pp.grad_scale);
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
        sum = vaddq_f32(sum, vbslq_f32(valid, vmulq_f32(half_v, vbslq_f32(use_c, vl_c, vl_u)), zero));
        vst1q_f32(dval + r, vbslq_f32(vbicq_u32(valid, use_c), grad_act4(vmulq_f32(vf_g, v_diff), k.bf16), zero));
    }
    ts.met[1] += vaddvq_f32(sum);
}

void value_loss_hl_gauss(const CpuMinGruJob& j, const Consts& k, Workspace& ts, uint32_t R, uint32_t R4) {
    const float* crt  = ts.HT.data() + static_cast<size_t>(k.O) * R4;
    float*       dcrt = ts.dHT.data() + static_cast<size_t>(k.O) * R4;
    const float  vf_s = j.pp.vf_coef * j.pp.grad_scale * HL_SIGMA_SQ;
    float total_vf    = 0.0f;

    for (uint32_t b = 0; b < HL_GAUSS_BINS; ++b) {
        for (uint32_t r = R; r < R4; ++r) dcrt[static_cast<size_t>(b) * R4 + r] = 0.0f;
    }

    for (uint32_t r = 0; r < R; ++r) {
        float max_z = -1e30f;
        for (uint32_t b = 0; b < HL_GAUSS_BINS; ++b) {
            max_z = std::max(max_z, crt[static_cast<size_t>(b) * R4 + r]);
        }
        float sum_e = 0.0f;
        for (uint32_t b = 0; b < HL_GAUSS_BINS; ++b) {
            sum_e += std::exp(crt[static_cast<size_t>(b) * R4 + r] - max_z);
        }
        const float lse_z = max_z + std::log(std::max(sum_e, 1e-20f));
        const float y_sym = std::clamp(ts.ret[r], HL_V_MIN, HL_V_MAX);

        float cdf_prev = 0.5f * mp_erf_f32((HL_V_MIN - y_sym) * HL_INV_SQRT2_SIGMA);
        const float cdf_hi = 0.5f * mp_erf_f32((HL_V_MAX - y_sym) * HL_INV_SQRT2_SIGMA);
        const float inv_Zq = 1.0f / std::max(cdf_hi - cdf_prev, 1e-12f);

        float vf_r = 0.0f;
        for (uint32_t b = 0; b < HL_GAUSS_BINS; ++b) {
            const float edge_hi = HL_V_MIN + static_cast<float>(b + 1u) * HL_DELTA;
            const float cdf_cur = (b + 1u == HL_GAUSS_BINS) ? cdf_hi
                                                            : (0.5f * mp_erf_f32((edge_hi - y_sym) * HL_INV_SQRT2_SIGMA));
            const float q  = std::max(0.0f, cdf_cur - cdf_prev) * inv_Zq;
            cdf_prev       = cdf_cur;
            const float lp = crt[static_cast<size_t>(b) * R4 + r] - lse_z;
            const float pr = std::exp(lp);
            vf_r -= q * lp;
            const float dz = std::clamp((pr - q) * vf_s, -1024.0f, 1024.0f);
            dcrt[static_cast<size_t>(b) * R4 + r] = k.bf16 ? round_to_bf16(dz) : round_to_half(dz);
        }
        total_vf += vf_r * HL_SIGMA_SQ;
    }
    ts.met[1] += total_vf;
}

void loss_discrete(const CpuMinGruJob& j, const Consts& k, Workspace& ts, uint32_t R, uint32_t R4) {
    constexpr uint32_t kMaxHead = 16u;
    const uint32_t     K_br     = j.pp.action_branches;
    const bool         masked   = j.pp.use_action_mask != 0u;
    const float32x4_t  zero = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f), illegal = vdupq_n_f32(kIllegal);
    const float32x4_t  ent_c  = vdupq_n_f32(j.pp.ent_coef), clip = vdupq_n_f32(j.pp.clip_coef);
    const float32x4_t  gscale = vdupq_n_f32(j.pp.grad_scale);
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
            const float*   lg = ts.HT.data() + static_cast<size_t>(off) * R4 + r;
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
        const float32x4_t adv       = vld1q_f32(ts.adv.data() + r);
        const float32x4_t log_ratio = vsubq_f32(new_lp, vld1q_f32(ts.old_lp.data() + r));
        const float32x4_t ratio     = exp4(vminq_f32(vmaxq_f32(log_ratio, vdupq_n_f32(-20.0f)), vdupq_n_f32(20.0f)));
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
                vst1q_f32(dl + static_cast<size_t>(a) * R4,
                          vbslq_f32(vandq_u32(valid, ok[off + a]), grad_act4(vmulq_f32(g, gscale), k.bf16), zero));
            }
            off += bs;
        }
    }
    ts.met[0] += vaddvq_f32(pg_sum);
    ts.met[2] += vaddvq_f32(ent_sum);
    ts.met[3] += vaddvq_f32(kl_sum);
    ts.met[4] += vaddvq_f32(clip_sum);
}

// Fused inline NEON heads forward + bias (HT[O1, R4] = Wh[O1, 32] @ x_top[R, 32]^T + bh[O1]) for O1 <= 9.
// Eliminates cblas_sgemm dispatch overhead + add_head_bias second pass on small head matrices.
void heads_fwd_bias_h32_neon(const Consts& k, Workspace& ts, uint32_t R, uint32_t R4) {
    const uint32_t O1    = k.O1;
    const float*   x_top = ts.LayerIn[k.L].data();
    const float*   Wh    = k.Wh.data();
    float*         HT    = ts.HT.data();

    uint32_t r0 = 0;
    for (; r0 + 4u <= R; r0 += 4u) {
        float32x4_t x0[8], x1[8], x2[8], x3[8];
        for (uint32_t q = 0; q < 8u; ++q) {
            x0[q] = vld1q_f32(x_top + static_cast<size_t>(r0 + 0u) * kH + q * 4u);
            x1[q] = vld1q_f32(x_top + static_cast<size_t>(r0 + 1u) * kH + q * 4u);
            x2[q] = vld1q_f32(x_top + static_cast<size_t>(r0 + 2u) * kH + q * 4u);
            x3[q] = vld1q_f32(x_top + static_cast<size_t>(r0 + 3u) * kH + q * 4u);
        }
        for (uint32_t a = 0; a < O1; ++a) {
            const float* wa = Wh + static_cast<size_t>(a) * kH;
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f);
            float32x4_t acc3 = vdupq_n_f32(0.0f);
            for (uint32_t q = 0; q < 8u; ++q) {
                const float32x4_t wq = vld1q_f32(wa + q * 4u);
                acc0 = vfmaq_f32(acc0, x0[q], wq);
                acc1 = vfmaq_f32(acc1, x1[q], wq);
                acc2 = vfmaq_f32(acc2, x2[q], wq);
                acc3 = vfmaq_f32(acc3, x3[q], wq);
            }
            const float32x4_t p01  = vpaddq_f32(acc0, acc1);
            const float32x4_t p23  = vpaddq_f32(acc2, acc3);
            const float32x4_t dots = vpaddq_f32(p01, p23);
            vst1q_f32(HT + static_cast<size_t>(a) * R4 + r0, vaddq_f32(dots, vdupq_n_f32(k.bh[a])));
        }
    }
    for (uint32_t a = 0; a < O1; ++a) {
        const float* wa = Wh + static_cast<size_t>(a) * kH;
        float*       ha = HT + static_cast<size_t>(a) * R4;
        for (uint32_t r = r0; r < R; ++r) {
            const float* xr = x_top + static_cast<size_t>(r) * kH;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (uint32_t q = 0; q < 8u; ++q) acc = vfmaq_f32(acc, vld1q_f32(xr + q * 4u), vld1q_f32(wa + q * 4u));
            ha[r] = vaddvq_f32(acc) + k.bh[a];
        }
        for (uint32_t r = R; r < R4; ++r) ha[r] = 0.0f;
    }
}

// Fused register-resident NEON heads backward (dWh += dHT @ x_top, dbh += sum(dHT), dCur = dHT^T @ Wh) for O1 <= 9.
// Processes 8 channels (2 NEON vectors) per L1D slice so dwh[O1][2] stays 100% in V-registers with zero spills.
void heads_bwd_all_h32_neon(const Consts& k, Workspace& ts, uint32_t R, uint32_t R4) {
    const uint32_t O1    = k.O1;
    const float*   x_top = ts.LayerIn[k.L].data();
    const float*   dHT   = ts.dHT.data();
    const float*   Wh    = k.Wh.data();
    float*         dWh   = ts.dWh.data();
    float*         dCur  = ts.dCur.data();

    double db_acc[9] = {};
    for (uint32_t q0 = 0; q0 < 8u; q0 += 2u) {
        const uint32_t c0 = q0 * 4u;
        float32x4_t dwh0[9], dwh1[9], w0[9], w1[9];
        for (uint32_t a = 0; a < O1; ++a) {
            dwh0[a] = vld1q_f32(dWh + static_cast<size_t>(a) * kH + c0 + 0u);
            dwh1[a] = vld1q_f32(dWh + static_cast<size_t>(a) * kH + c0 + 4u);
            w0[a]   = vld1q_f32(Wh  + static_cast<size_t>(a) * kH + c0 + 0u);
            w1[a]   = vld1q_f32(Wh  + static_cast<size_t>(a) * kH + c0 + 4u);
        }
        for (uint32_t r = 0; r < R; ++r) {
            const float32x4_t x0 = vld1q_f32(x_top + static_cast<size_t>(r) * kH + c0 + 0u);
            const float32x4_t x1 = vld1q_f32(x_top + static_cast<size_t>(r) * kH + c0 + 4u);
            float32x4_t dc0 = vdupq_n_f32(0.0f);
            float32x4_t dc1 = vdupq_n_f32(0.0f);
            for (uint32_t a = 0; a < O1; ++a) {
                const float dl = dHT[static_cast<size_t>(a) * R4 + r];
                if (q0 == 0u) db_acc[a] += static_cast<double>(dl);
                dwh0[a] = vfmaq_n_f32(dwh0[a], x0, dl);
                dwh1[a] = vfmaq_n_f32(dwh1[a], x1, dl);
                dc0     = vfmaq_n_f32(dc0, w0[a], dl);
                dc1     = vfmaq_n_f32(dc1, w1[a], dl);
            }
            vst1q_f32(dCur + static_cast<size_t>(r) * kH + c0 + 0u, dc0);
            vst1q_f32(dCur + static_cast<size_t>(r) * kH + c0 + 4u, dc1);
        }
        for (uint32_t a = 0; a < O1; ++a) {
            vst1q_f32(dWh + static_cast<size_t>(a) * kH + c0 + 0u, dwh0[a]);
            vst1q_f32(dWh + static_cast<size_t>(a) * kH + c0 + 4u, dwh1[a]);
        }
    }
    for (uint32_t a = 0; a < O1; ++a) ts.dbh[a] += static_cast<float>(db_acc[a]);
}

void process_seq_chunk(const CpuMinGruJob& j, const Consts& k, Workspace& ts, uint32_t s0, uint32_t S) {
    const uint32_t T  = j.T;
    const uint32_t K  = k.K;
    const uint32_t L  = k.L;
    const uint32_t O1 = k.O1;
    const uint32_t R  = T * S;
    const uint32_t R4 = (R + kLanes - 1u) & ~(kLanes - 1u);

    const bool use_hybrid_f16 = k.use_sme2 && !k.bf16;
    sme2::Sme2Ticket fwd_tk(use_hybrid_f16 ? sme2::default_sme2_tickets() : 64);
    const bool fwd_sme = k.use_sme2 && (!use_hybrid_f16 || fwd_tk.held);

    gather_sequences(j, k, ts, s0, S, fwd_sme);

    // 1. Encoder + MinGRU + Heads Forward (2-Ticket Apple M4 SME2 + Parallel Zero-Pack FP16->FP32 NEON Hybrid!)
    auto sme_nt = [&](uint32_t M, uint32_t N, uint32_t Kd, const uint16_t* Ap, const uint16_t* Bp, bool acc, float* C) {
        if (k.bf16) sme2::gemm_nt_packed_bf16(M, N, Kd, Ap, Bp, acc, C);
        else        sme2::gemm_nt_packed_f16(M, N, Kd, Ap, Bp, acc, C);
    };
    auto sme_tn_acc = [&](uint32_t M, uint32_t N, uint32_t Kd, const uint16_t* A16, const uint16_t* B16, float* C) {
        if (k.bf16) sme2::gemm_tn_acc_bf16(M, N, Kd, A16, B16, C);
        else        sme2::gemm_tn_acc_f16(M, N, Kd, A16, B16, C);
    };

    if (k.use_sme2) {
        if (fwd_sme) {
            sme_nt(R, kH, K, ts.Apack.data(), k.We_pack.data(), false, ts.EncU.data());
            bias_silu_h32(ts.EncU.data(), ts.LayerIn[0].data(), (L > 0u) ? ts.LayerIn16[0].data() : nullptr,
                          (L > 0u) ? ts.Apack.data() : nullptr, ts.EncDSiLU.data(), k.be.data(), R, k.bf16);
            for (uint32_t l = 0; l < L; ++l) {
                sme_nt(R, kH3, kH, ts.Apack.data(), k.Wb_pack[l].data(), false, ts.Gates[l].data());
                uint16_t* next_x16   = (l + 1u < L) ? ts.LayerIn16[l + 1u].data() : nullptr;
                uint16_t* next_xpack = (l + 1u < L) ? ts.Apack.data()             : nullptr;
                mingru_fwd_scan_h32(ts.Gates[l].data(), ts.LayerIn[l].data(), ts.H0[l].data(), ts.dones.data(),
                                    k.bb[l].data(), ts.MgOut[l].data(), ts.LayerIn[l + 1u].data(),
                                    next_x16, next_xpack, T, S, k.bf16, k.rms_norm);
            }
        } else {
            sme2::neon_gemm_nn_f16(R, kH, K, ts.X16.data(), k.We_T_16.data(), false, ts.EncU.data());
            bias_silu_h32(ts.EncU.data(), ts.LayerIn[0].data(), (L > 0u) ? ts.LayerIn16[0].data() : nullptr,
                          nullptr, ts.EncDSiLU.data(), k.be.data(), R, false);
            for (uint32_t l = 0; l < L; ++l) {
                sme2::neon_gemm_nn_f16(R, kH3, kH, ts.LayerIn16[l].data(), k.Wb_T_16[l].data(), false, ts.Gates[l].data());
                uint16_t* next_x16 = (l + 1u < L) ? ts.LayerIn16[l + 1u].data() : nullptr;
                mingru_fwd_scan_h32(ts.Gates[l].data(), ts.LayerIn[l].data(), ts.H0[l].data(), ts.dones.data(),
                                    k.bb[l].data(), ts.MgOut[l].data(), ts.LayerIn[l + 1u].data(),
                                    next_x16, nullptr, T, S, false, k.rms_norm);
            }
        }
    } else {
        gemm(false, true, R, kH, K, ts.X.data(), K, k.We.data(), K, 0.0f, ts.EncU.data(), kH);
        bias_silu_h32(ts.EncU.data(), ts.LayerIn[0].data(), nullptr, nullptr, ts.EncDSiLU.data(), k.be.data(), R, k.bf16);
        for (uint32_t l = 0; l < L; ++l) {
            gemm(false, true, R, kH3, kH, ts.LayerIn[l].data(), kH, k.Wb[l].data(), kH, 0.0f, ts.Gates[l].data(), kH3);
            mingru_fwd_scan_h32(ts.Gates[l].data(), ts.LayerIn[l].data(), ts.H0[l].data(), ts.dones.data(),
                                k.bb[l].data(), ts.MgOut[l].data(), ts.LayerIn[l + 1u].data(), nullptr, nullptr, T, S,
                                k.bf16, k.rms_norm);
        }
    }
    if (O1 <= 9u) {
        heads_fwd_bias_h32_neon(k, ts, R, R4);
    } else {
        gemm(false, true, O1, R, kH, k.Wh.data(), kH, ts.LayerIn[L].data(), kH, 0.0f, ts.HT.data(), R4);
        add_head_bias(k, ts, R, R4);
    }

    // 2. Inline per-sequence GAE / V-Trace (--gae-recompute / --vtrace-lag) + 4-wide NEON PPO policy & value loss
    if (k.hl_gauss && (j.gae_recompute != 0u || j.vtrace_lag != 0u)) compute_hl_gauss_values(k, ts, R, R4);
    if (j.vtrace_lag != 0u) compute_vtrace_ratios_discrete(j, ts, R4);
    if (j.gae_recompute != 0u) compute_gae_chunk(j, k, ts, T, S, R4);
    else if (j.vtrace_lag != 0u) apply_vtrace_ret_chunk(j, k, ts, R, R4);
    if (k.hl_gauss) value_loss_hl_gauss(j, k, ts, R, R4);
    else            value_loss(j, k, ts, R, R4);
    loss_discrete(j, k, ts, R, R4);

    // 3. Heads + Transcendental-Free MinGRU + Encoder Backward
    if (O1 <= 9u) {
        heads_bwd_all_h32_neon(k, ts, R, R4);
    } else {
        gemm(false, false, O1, kH, R, ts.dHT.data(), R4, ts.LayerIn[L].data(), kH, 1.0f, ts.dWh.data(), kH);
        for (uint32_t a = 0; a < O1; ++a) ts.dbh[a] += sum_first(ts.dHT.data() + static_cast<size_t>(a) * R4, R);
        gemm(true, false, R, kH, O1, ts.dHT.data(), R4, k.Wh.data(), kH, 0.0f, ts.dCur.data(), kH);
    }

    if (k.use_sme2) {
        if (fwd_sme) {
            for (int li = static_cast<int>(L) - 1; li >= 0; --li) {
                const uint32_t l = static_cast<uint32_t>(li);
                mingru_bwd_scan_h32(ts.dCur.data(), ts.LayerIn[l].data(), ts.MgOut[l].data(), ts.Gates[l].data(),
                                    ts.H0[l].data(), ts.dones.data(), nullptr, ts.dGates16.data(), ts.Apack.data(),
                                    ts.dSkip.data(), ts.dbb[l].data(), T, S, k.bf16, k.rms_norm);
                sme_tn_acc(R, kH3, kH, ts.dGates16.data(), ts.LayerIn16[l].data(), ts.dWb[l].data());
                sme_nt(R, kH, kH3, ts.Apack.data(), k.Wbt_pack[l].data(), true, ts.dSkip.data());
                std::swap(ts.dCur, ts.dSkip);
            }
            mul_colsum_h32(ts.dCur.data(), ts.dCur16.data(), ts.EncDSiLU.data(), ts.dbe.data(), R, k.bf16);
            sme_tn_acc(R, kH, K, ts.dCur16.data(), ts.X16.data(), ts.dWe.data());
        } else {
            for (int li = static_cast<int>(L) - 1; li >= 0; --li) {
                const uint32_t l = static_cast<uint32_t>(li);
                mingru_bwd_scan_h32(ts.dCur.data(), ts.LayerIn[l].data(), ts.MgOut[l].data(), ts.Gates[l].data(),
                                    ts.H0[l].data(), ts.dones.data(), nullptr, ts.dGates16.data(), nullptr,
                                    ts.dSkip.data(), ts.dbb[l].data(), T, S, false, k.rms_norm);
                sme2::neon_gemm_tn_acc_f16(R, kH3, kH, ts.dGates16.data(), ts.LayerIn16[l].data(), ts.dWb[l].data());
                sme2::neon_gemm_nn_f16(R, kH, kH3, ts.dGates16.data(), k.Wb_16[l].data(), true, ts.dSkip.data());
                std::swap(ts.dCur, ts.dSkip);
            }
            mul_colsum_h32(ts.dCur.data(), ts.dCur16.data(), ts.EncDSiLU.data(), ts.dbe.data(), R, false);
            sme2::neon_gemm_tn_acc_f16(R, kH, K, ts.dCur16.data(), ts.X16.data(), ts.dWe.data());
        }
    } else {
        for (int li = static_cast<int>(L) - 1; li >= 0; --li) {
            const uint32_t l = static_cast<uint32_t>(li);
            mingru_bwd_scan_h32(ts.dCur.data(), ts.LayerIn[l].data(), ts.MgOut[l].data(), ts.Gates[l].data(),
                                ts.H0[l].data(), ts.dones.data(), ts.dGates.data(), nullptr, nullptr, ts.dSkip.data(),
                                ts.dbb[l].data(), T, S, k.bf16, k.rms_norm);
            gemm(true, false, kH3, kH, R, ts.dGates.data(), kH3, ts.LayerIn[l].data(), kH, 1.0f, ts.dWb[l].data(), kH);
            gemm(false, false, R, kH, kH3, ts.dGates.data(), kH3, k.Wb[l].data(), kH, 1.0f, ts.dSkip.data(), kH);
            std::swap(ts.dCur, ts.dSkip);
        }
        mul_colsum_h32(ts.dCur.data(), nullptr, ts.EncDSiLU.data(), ts.dbe.data(), R, k.bf16);
        gemm(true, false, kH, K, R, ts.dCur.data(), kH, ts.X.data(), K, 1.0f, ts.dWe.data(), K);
    }
}

}  // namespace

struct CpuMinGru::Impl {
    uint32_t                 max_seq_chunk = 16u;
    std::vector<std::thread> workers;
    std::vector<Workspace>   states;
    std::mutex               mu;
    std::condition_variable  cv_start, cv_done;
    uint64_t                 generation = 0;
    uint32_t                 running    = 0;
    bool                     stopping   = false;
    const CpuMinGruJob*      job        = nullptr;
    Consts                   consts;
    uint32_t                 num_chunks = 0;
    uint32_t                 seq_chunk  = 0;
    std::atomic<uint32_t>    next_chunk{0};

    void work(Workspace& ts) {
        const CpuMinGruJob& j = *job;
        ts.reset(consts, j.T, seq_chunk, j.pp.action_branches);
        for (;;) {
            const uint32_t c = next_chunk.fetch_add(1u, std::memory_order_relaxed);
            if (c >= num_chunks) break;
            const uint32_t s0 = j.seq_begin + c * seq_chunk;
            process_seq_chunk(j, consts, ts, s0, std::min(seq_chunk, j.seq_end - s0));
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

CpuMinGru::CpuMinGru(uint32_t workers, uint32_t max_seq_chunk) : impl_(new Impl) {
    impl_->max_seq_chunk = std::clamp(max_seq_chunk, 1u, 64u);
    impl_->states.resize(workers + 1u);
    for (uint32_t i = 0; i < workers; ++i) impl_->workers.emplace_back([this, i] { impl_->worker_loop(i + 1u); });
}

CpuMinGru::~CpuMinGru() {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stopping = true;
    }
    impl_->cv_start.notify_all();
    for (auto& t : impl_->workers) t.join();
}

uint32_t CpuMinGru::threads() const { return static_cast<uint32_t>(impl_->workers.size()) + 1u; }

void CpuMinGru::run(const CpuMinGruJob& job) {
    Impl& m = *impl_;
    float* out = job.partial;
    std::memset(out, 0, (static_cast<size_t>(job.padded_params) + 8u) * sizeof(float));
    if (job.seq_end <= job.seq_begin) return;

    m.consts.load(job);
    m.job = &job;
    const uint32_t seqs = job.seq_end - job.seq_begin;
    const uint32_t per  = (seqs + threads() * 3u - 1u) / (threads() * 3u);
    m.seq_chunk  = std::clamp((per + 3u) & ~3u, std::min(4u, seqs), std::min(m.max_seq_chunk, seqs));
    m.num_chunks = (seqs + m.seq_chunk - 1u) / m.seq_chunk;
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

    auto add_vec = [](float* dst, const float* src, size_t n) {
        size_t i = 0;
        for (; i + 4u <= n; i += 4u) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        for (; i < n; ++i) dst[i] += src[i];
    };
    const Consts&  k    = m.consts;
    const uint32_t used = helpers > 0u ? static_cast<uint32_t>(m.states.size()) : 1u;
    for (uint32_t t = 0; t < used; ++t) {
        const Workspace& ts = m.states[t];
        add_vec(out + job.w_enc_off, ts.dWe.data(), ts.dWe.size());
        add_vec(out + job.b_enc_off, ts.dbe.data(), kH);
        for (uint32_t l = 0; l < k.L; ++l) {
            add_vec(out + job.w_blk_off[l], ts.dWb[l].data(), ts.dWb[l].size());
            add_vec(out + job.b_blk_off[l], ts.dbb[l].data(), kH3);
        }
        add_vec(out + job.w_act_off, ts.dWh.data(), static_cast<size_t>(k.O) * kH);
        add_vec(out + job.b_act_off, ts.dbh.data(), k.O);
        add_vec(out + job.w_crt_off, ts.dWh.data() + static_cast<size_t>(k.O) * kH, static_cast<size_t>(k.C_bins) * kH);
        add_vec(out + job.b_crt_off, ts.dbh.data() + k.O, k.C_bins);
        for (uint32_t q = 0; q < kMetrics; ++q) out[job.padded_params + q] += ts.met[q];
    }
}

CpuMinGruShare::CpuMinGruShare(id<MTLDevice> device, uint32_t row_floats, uint32_t workers, float fixed_share)
    : cpu_(workers), auto_(fixed_share < 0.0f), debug_(std::getenv("MP_CPU_SHARE_DEBUG") != nullptr) {
    bal_[idx(MinGruShareKind::Sync)].share.store(auto_ ? kInitialShare : std::min(fixed_share, kMaxShareSync));
    bal_[idx(MinGruShareKind::Lag)].share.store(auto_ ? kInitialLag : std::min(fixed_share, kMaxShareLag));
    for (Balance& b : bal_) b.lead_target = kInitialLead;
    ready_       = [device newSharedEvent];
    row_buf_     = [device newBufferWithLength:static_cast<NSUInteger>(row_floats) * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    thread_      = std::thread([this] { loop(); });
}

CpuMinGruShare::~CpuMinGruShare() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stopping_.store(true);
    }
    cv_.notify_all();
    thread_.join();
    for (const MinGruShareKind kind : {MinGruShareKind::Sync, MinGruShareKind::Lag}) {
        const Balance& b  = bal_[idx(kind)];
        const Stats&   st = b.stats;
        if (!debug_ || st.jobs == 0u) continue;
        const double n = static_cast<double>(st.jobs);
        std::fprintf(stderr,
                     "[cpu-mingru] %s: %llu jobs: share %.3f | CPU %.3f ms, GPU %.3f ms/job | delay %.1f us, lead %.1f us | "
                     "GPU waited in %llu jobs (%.1f us avg, %llu late handover) | lead target %.0f us\n",
                     kind == MinGruShareKind::Lag ? "lag" : "sync",
                     static_cast<unsigned long long>(st.jobs), st.share / n, st.cpu_s / n * 1e3,
                     st.gpu_s / n * 1e3, st.delay_s / n * 1e6, st.lead_s / n * 1e6,
                     static_cast<unsigned long long>(st.late), st.idle_s / n * 1e6,
                     static_cast<unsigned long long>(st.late_handover), b.lead_target * 1e6);
    }
}

uint32_t CpuMinGruShare::gpu_sequences(uint32_t mb_total, uint32_t seqs_per_tile, MinGruShareKind kind) const {
    const uint32_t tile = std::max(1u, seqs_per_tile);
    const float    p    = share(kind);
    if (p <= 0.0f || mb_total <= tile) return mb_total;
    uint32_t gpu = (static_cast<uint32_t>(static_cast<float>(mb_total) * (1.0f - p)) / tile) * tile;
    if (gpu == 0u) gpu = tile;
    return (gpu >= mb_total) ? mb_total : gpu;
}

uint64_t CpuMinGruShare::submit(const CpuMinGruJob& job, MinGruShareKind kind, const uint32_t* perm_segment,
                                uint32_t perm_len) {
    std::lock_guard<std::mutex> lk(mu_);
    Job& j = jobs_.emplace_back();
    j.job  = job;
    j.kind = kind;
    j.v    = ++next_v_;
    if (perm_segment != nullptr) {
        j.perm.assign(perm_segment, perm_segment + perm_len);
        j.job.perm      = j.perm.data();
        j.job.mb_offset = 0u;
    }
    cv_.notify_all();
    return j.v;
}

CpuMinGruShare::Job* CpuMinGruShare::find_locked(uint64_t v) {
    if (jobs_.empty() || v < jobs_.front().v || v > jobs_.back().v) return nullptr;
    return &jobs_[static_cast<size_t>(v - jobs_.front().v)];
}

void CpuMinGruShare::set_gpu_part(uint64_t v, id<MTLCommandBuffer> cb, uint32_t mb_gpu) {
    std::lock_guard<std::mutex> lk(mu_);
    if (Job* j = find_locked(v)) {
        j->gpu_part = cb;
        j->mb_gpu   = mb_gpu;
    }
}

void CpuMinGruShare::commit_after(uint64_t v, id<MTLCommandBuffer> cb) {
    std::lock_guard<std::mutex> lk(mu_);
    Job* j = find_locked(v);
    if (j == nullptr) {
        [cb commit];
        return;
    }
    j->after = cb;
    if (j->done) {
        j->handed_late = true;
        commit_locked(*j);
    }
}

void CpuMinGruShare::wait_committed(uint64_t v) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] {
        const Job* j = find_locked(v);
        return j == nullptr || j->committed;
    });
}

void CpuMinGruShare::commit_locked(Job& j) {
    [j.after commit];
    j.committed = true;
    j.t_commit  = host_now();
    cv_.notify_all();
}

void CpuMinGruShare::loop() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) {
        Job* j = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stopping_ || find_locked(next_run_) != nullptr; });
            j = find_locked(next_run_);
            if (j == nullptr) return;
        }
        run(*j);
        ++next_run_;
    }
}

void CpuMinGruShare::run(Job& j) {
    const double t_wait = host_now();
    while (ready_.signaledValue < j.v) {
        if (stopping_.load(std::memory_order_relaxed) && host_now() - t_wait > kStopTimeout) {
            std::fprintf(stderr, "[metalpuffer] ERROR: CPU MinGRU share job %llu never became ready\n",
                         static_cast<unsigned long long>(j.v));
            return;
        }
    }
    const double t_ready = host_now();
    {
        std::lock_guard<std::mutex> lk(mu_);
        learn_locked();
    }
    cpu_.run(j.job);
    const double t_done = host_now();
    std::lock_guard<std::mutex> lk(mu_);
    j.t_ready = t_ready;
    j.t_done  = t_done;
    j.done    = true;
    if (j.after != nil && !j.committed) commit_locked(j);
    cv_.notify_all();
}

void CpuMinGruShare::learn_locked() {
    while (!jobs_.empty()) {
        const Job& f = jobs_.front();
        if (!f.done || !f.committed || f.v >= next_run_) break;
        const bool timed = f.gpu_part != nil;
        if (timed && (f.gpu_part.status < MTLCommandBufferStatusCompleted ||
                      f.after.status < MTLCommandBufferStatusCompleted)) {
            break;
        }
        if (timed) learn_from(f);
        jobs_.pop_front();
    }
}

void CpuMinGruShare::learn_from(const Job& j) {
    Balance&     b       = bal_[idx(j.kind)];
    const float  max_sh  = (j.kind == MinGruShareKind::Lag) ? kMaxShareLag : kMaxShareSync;
    const double seq_cpu = static_cast<double>(j.job.seq_end - j.job.seq_begin);
    const double seq_gpu = static_cast<double>(j.mb_gpu);
    const double seq_mb  = static_cast<double>(j.job.seq_end);
    const double g0 = j.gpu_part.GPUStartTime, g1 = j.gpu_part.GPUEndTime, a0 = j.after.GPUStartTime;
    if (!(g1 > g0) || seq_cpu <= 0.0 || seq_gpu <= 0.0) return;
    const double idle     = std::max(0.0, a0 - g1);
    const double lead     = g1 - j.t_commit;
    const double delay    = j.t_ready - g0;
    const bool   cpu_wait = j.handed_late || (idle > kIdleTolerance && lead < kLateLead);
    if (debug_) {
        Stats& st = b.stats;
        ++st.jobs;
        st.share   += seq_cpu / seq_mb;
        st.cpu_s   += j.t_done - j.t_ready;
        st.gpu_s   += g1 - g0;
        st.lead_s  += lead;
        st.delay_s += delay;
        if (cpu_wait) {
            ++st.late;
            st.idle_s += idle;
            if (j.handed_late) ++st.late_handover;
        }
    }
    if (!auto_) return;
    smooth(b.rate_cpu, seq_cpu / std::max(j.t_done - j.t_ready, 1e-6));
    smooth(b.rate_gpu, seq_gpu / (g1 - g0));
    b.lead_target = cpu_wait ? std::min(b.lead_target + kLeadUp, kMaxLead)
                             : std::max(b.lead_target - kLeadDown, kMinLead);
    const double s_per_seq = 1.0 / b.rate_gpu + 1.0 / b.rate_cpu;
    const float  step      = static_cast<float>(kGain * (lead - b.lead_target) / (s_per_seq * seq_mb));
    const float  cur       = b.share.load(std::memory_order_relaxed);
    b.share.store(std::clamp(cur + std::clamp(step, -kMaxStep, kMaxStep), kMinShare, max_sh),
                  std::memory_order_relaxed);
}

}  // namespace mp
