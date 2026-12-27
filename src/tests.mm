#include "metal_ctx.hpp"
#include "rnd.hpp"
#include "td3.hpp"
#include "flash_spec.hpp"
#include "cpu_ppo.hpp"
#include "cpu_share.hpp"
#include "../envs/squared.h"
#include "../envs/snake.h"
#include "../envs/breakout.h"
#include "../shaders/physics2d.h"
#define XP_ENABLE_SELFTEST 1
#include "../shaders/xpbd.h"

#import <dispatch/dispatch.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace mp {

namespace {

static inline double t_now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static inline double symlog_d(double x) {
    return std::copysign(std::log(1.0 + std::fabs(x)), x);
}

static inline double sigmoid_d(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// ============================================================================
// Exact CPU FP64 Reference Forward + PPO / KL-PPO / BC Loss
// Covers: Conv2D (+ hybrid flat), Discrete/MultiDiscrete/Continuous/ContinuousTanh,
//         Action Masking, Symlog Critic, Asymmetric CTDE Critic, KL-Anchor, BC NLL
// ============================================================================
struct CpuFp64Net {
    uint32_t   obs_dim, c_obs_dim, enc_in_dim, H, L, O, T, B, N;
    uint32_t   arch_type  = ARCH_MINGRU;
    uint32_t   loop_depth = 1u;
    ActionSpec act_spec{};
    ConvSpec   conv{};
    EntitySpec entity{};
    bool       use_mask   = false;
    bool       use_symlog = false;
    bool       bc_mode    = false;

    std::vector<double> W_c1, b_c1, W_c2, b_c2;
    std::vector<double> W_ent, b_ent, W_sa_qkv, b_sa_qkv, W_sa_out, b_sa_out, W_q, b_q, W_kv, b_kv;
    std::vector<double> W_enc, b_enc;
    std::vector<std::vector<double>> W_blk, b_blk, b_loop, g_loop;
    std::vector<double> W_actor, b_actor, log_std;
    std::vector<double> W_c_fc1, b_c_fc1, W_c_fc2, b_c_fc2;
    std::vector<double> W_critic, b_critic;

    std::vector<double>  obs;         // [N, obs_dim]
    std::vector<double>  c_obs;       // [N, c_obs_dim] (optional CTDE)
    std::vector<double>  h0_all;      // [L, B, H]
    std::vector<double>  dones;       // [N]
    std::vector<int32_t> actions_i32; // [N * K]
    std::vector<double>  actions_f64; // [N * D]
    std::vector<uint8_t> masks;       // [N * O]
    std::vector<double>  old_lp;      // [N]
    std::vector<double>  old_val;     // [N]
    std::vector<double>  adv;         // [N]
    std::vector<double>  ret;         // [N]
    std::vector<double>  ref_logits;  // [N * O]
    std::vector<double>  ref_log_std; // [D]
    double clip_coef, vf_coef, ent_coef, kl_coef;

    static void conv2d_3x3_silu_d(
        const double* x, uint32_t N, uint32_t in_stride,
        const std::vector<double>& W, const std::vector<double>& b,
        std::vector<double>& out,
        uint32_t C_in, uint32_t H_in, uint32_t W_in,
        uint32_t C_out, uint32_t H_out, uint32_t W_out, uint32_t stride
    ) {
        out.assign(static_cast<size_t>(N) * C_out * H_out * W_out, 0.0);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t oc = 0; oc < C_out; ++oc) {
                for (uint32_t oh = 0; oh < H_out; ++oh) {
                    int ih0 = static_cast<int>(oh * stride) - 1;
                    for (uint32_t ow = 0; ow < W_out; ++ow) {
                        int iw0 = static_cast<int>(ow * stride) - 1;
                        double acc = b[oc];
                        for (uint32_t ic = 0; ic < C_in; ++ic) {
                            for (int kh = 0; kh < 3; ++kh) {
                                int ih = ih0 + kh;
                                if (ih < 0 || ih >= static_cast<int>(H_in)) continue;
                                for (int kw = 0; kw < 3; ++kw) {
                                    int iw = iw0 + kw;
                                    if (iw < 0 || iw >= static_cast<int>(W_in)) continue;
                                    double xv = x[n * in_stride + (ic * H_in + static_cast<uint32_t>(ih)) * W_in + static_cast<uint32_t>(iw)];
                                    double wv = W[((oc * C_in + ic) * 3u + static_cast<uint32_t>(kh)) * 3u + static_cast<uint32_t>(kw)];
                                    acc += xv * wv;
                                }
                            }
                        }
                        out[((n * C_out + oc) * H_out + oh) * W_out + ow] = acc * sigmoid_d(acc);
                    }
                }
            }
        }
    }

    double forward_loss(std::vector<double>* out_head = nullptr,
                        std::vector<double>* out_values = nullptr) const {
        // 0. Optional Conv2D front-end + hybrid flat concat
        std::vector<double> enc_in_buf;
        const double* enc_in = obs.data();
        if (conv.enabled()) {
            std::vector<double> c1_out, c2_out;
            conv2d_3x3_silu_d(obs.data(), N, obs_dim, W_c1, b_c1, c1_out,
                              conv.c_in, conv.h_in, conv.w_in, conv.c1, conv.h1, conv.w1, conv.s1);
            conv2d_3x3_silu_d(c1_out.data(), N, conv.c1_out_elems(), W_c2, b_c2, c2_out,
                              conv.c1, conv.h1, conv.w1, conv.c2, conv.h2, conv.w2, conv.s2);
            enc_in_buf.assign(static_cast<size_t>(N) * enc_in_dim, 0.0);
            uint32_t c2e = conv.c2_out_elems();
            uint32_t foff = conv.c_in * conv.h_in * conv.w_in;
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t j = 0; j < c2e; ++j) enc_in_buf[n * enc_in_dim + j] = c2_out[n * c2e + j];
                for (uint32_t f = 0; f < conv.flat_dim; ++f) enc_in_buf[n * enc_in_dim + c2e + f] = obs[n * obs_dim + foff + f];
            }
            enc_in = enc_in_buf.data();
        } else if (entity.enabled()) {
            const uint32_t ego = entity.ego_dim;
            const uint32_t K   = entity.max_entities;
            const uint32_t ed  = entity.ent_dim;
            const uint32_t Dm  = entity.embed_dim;
            const uint32_t nH  = entity.num_heads;
            const uint32_t dh  = entity.head_dim();
            const double inv_sqrt_dh = 1.0 / std::sqrt(static_cast<double>(dh));

            enc_in_buf.assign(static_cast<size_t>(N) * enc_in_dim, 0.0);
            std::vector<double> Q(Dm), ent_h(static_cast<size_t>(K) * Dm), KV(static_cast<size_t>(K) * 2u * Dm);
            std::vector<uint8_t> mk(K);
            std::vector<double> scores(K), attn(K);

            for (uint32_t n = 0; n < N; ++n) {
                const double* row = obs.data() + static_cast<size_t>(n) * obs_dim;
                double* dst = enc_in_buf.data() + static_cast<size_t>(n) * enc_in_dim;
                for (uint32_t d = 0; d < ego; ++d) dst[d] = row[d];

                for (uint32_t m = 0; m < Dm; ++m) {
                    double acc = b_q[m];
                    for (uint32_t d = 0; d < ego; ++d) acc += W_q[m * ego + d] * row[d];
                    Q[m] = acc;
                }
                uint32_t active = 0u;
                for (uint32_t e = 0; e < K; ++e) {
                    const double* erow = row + ego + e * ed;
                    mk[e] = (erow[ed - 1u] > 0.5) ? 1u : 0u;
                    if (mk[e]) {
                        active++;
                        for (uint32_t m = 0; m < Dm; ++m) {
                            double acc = b_ent[m];
                            for (uint32_t d = 0; d < ed; ++d) acc += W_ent[m * ed + d] * erow[d];
                            ent_h[e * Dm + m] = acc * sigmoid_d(acc);
                        }
                    } else {
                        for (uint32_t m = 0; m < Dm; ++m) ent_h[e * Dm + m] = 0.0;
                    }
                }
                if (entity.self_attn) {
                    std::vector<double> qkv(static_cast<size_t>(K) * 3u * Dm, 0.0);
                    for (uint32_t e = 0; e < K; ++e) {
                        if (!mk[e]) continue;
                        for (uint32_t m = 0; m < 3u * Dm; ++m) {
                            double acc = b_sa_qkv[m];
                            for (uint32_t d = 0; d < Dm; ++d) acc += W_sa_qkv[m * Dm + d] * ent_h[e * Dm + d];
                            qkv[e * (3u * Dm) + m] = acc;
                        }
                    }
                    std::vector<double> sa_ctx(static_cast<size_t>(K) * Dm, 0.0);
                    for (uint32_t i = 0; i < K; ++i) {
                        if (!mk[i]) continue;
                        for (uint32_t hd = 0; hd < nH; ++hd) {
                            uint32_t c0 = hd * dh;
                            double max_s = -1e30;
                            for (uint32_t j = 0; j < K; ++j) {
                                if (mk[j]) {
                                    double dot = 0.0;
                                    for (uint32_t d = 0; d < dh; ++d)
                                        dot += qkv[i * (3u * Dm) + c0 + d] * qkv[j * (3u * Dm) + Dm + c0 + d];
                                    scores[j] = dot * inv_sqrt_dh;
                                    if (scores[j] > max_s) max_s = scores[j];
                                } else {
                                    scores[j] = -1e30;
                                }
                            }
                            double se = 0.0;
                            for (uint32_t j = 0; j < K; ++j) {
                                attn[j] = mk[j] ? std::exp(scores[j] - max_s) : 0.0;
                                se += attn[j];
                            }
                            for (uint32_t j = 0; j < K; ++j) attn[j] /= std::max(se, 1e-20);
                            for (uint32_t d = 0; d < dh; ++d) {
                                double cv = 0.0;
                                for (uint32_t j = 0; j < K; ++j)
                                    if (mk[j]) cv += attn[j] * qkv[j * (3u * Dm) + 2u * Dm + c0 + d];
                                sa_ctx[i * Dm + c0 + d] = cv;
                            }
                        }
                    }
                    std::vector<double> ent_h1(static_cast<size_t>(K) * Dm, 0.0);
                    for (uint32_t e = 0; e < K; ++e) {
                        if (!mk[e]) continue;
                        for (uint32_t m = 0; m < Dm; ++m) {
                            double acc = b_sa_out[m];
                            for (uint32_t d = 0; d < Dm; ++d) acc += W_sa_out[m * Dm + d] * sa_ctx[e * Dm + d];
                            ent_h1[e * Dm + m] = ent_h[e * Dm + m] + acc;
                        }
                    }
                    ent_h.swap(ent_h1);
                }
                for (uint32_t e = 0; e < K; ++e) {
                    if (mk[e]) {
                        for (uint32_t m = 0; m < 2u * Dm; ++m) {
                            double acc = b_kv[m];
                            for (uint32_t d = 0; d < Dm; ++d) acc += W_kv[m * Dm + d] * ent_h[e * Dm + d];
                            KV[e * (2u * Dm) + m] = acc;
                        }
                    }
                }
                double inv_cnt = (active > 0u) ? (1.0 / static_cast<double>(active)) : 0.0;
                for (uint32_t hd = 0; hd < nH; ++hd) {
                    uint32_t c0 = hd * dh;
                    double max_s = -1e30;
                    for (uint32_t e = 0; e < K; ++e) {
                        if (mk[e]) {
                            double dot = 0.0;
                            for (uint32_t j = 0; j < dh; ++j) dot += Q[c0 + j] * KV[e * (2u * Dm) + c0 + j];
                            scores[e] = dot * inv_sqrt_dh;
                            if (scores[e] > max_s) max_s = scores[e];
                        } else {
                            scores[e] = -1e30;
                        }
                    }
                    if (active > 0u) {
                        double se = 0.0;
                        for (uint32_t e = 0; e < K; ++e) {
                            attn[e] = mk[e] ? std::exp(scores[e] - max_s) : 0.0;
                            se += attn[e];
                        }
                        for (uint32_t e = 0; e < K; ++e) attn[e] /= std::max(se, 1e-20);
                    } else {
                        for (uint32_t e = 0; e < K; ++e) attn[e] = 0.0;
                    }
                    for (uint32_t j = 0; j < dh; ++j) {
                        double cv = 0.0, pv = 0.0;
                        for (uint32_t e = 0; e < K; ++e) {
                            if (mk[e]) {
                                cv += attn[e] * KV[e * (2u * Dm) + Dm + c0 + j];
                                pv += ent_h[e * Dm + c0 + j];
                            }
                        }
                        dst[ego + c0 + j]      = cv;
                        dst[ego + Dm + c0 + j] = pv * inv_cnt;
                    }
                }
            }
            enc_in = enc_in_buf.data();
        }

        // 1. Encoder: enc_in @ W_enc^T + b_enc -> SiLU
        std::vector<double> x(static_cast<size_t>(N) * H, 0.0);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t h = 0; h < H; ++h) {
                double acc = b_enc[h];
                for (uint32_t d = 0; d < enc_in_dim; ++d) {
                    acc += enc_in[n * enc_in_dim + d] * W_enc[h * enc_in_dim + d];
                }
                x[n * H + h] = acc * sigmoid_d(acc);
            }
        }

        // 2. L layers of either MLP (1-pass or R-pass Looped Residual SiLU) or fused [MinGRU + Highway]
        for (uint32_t l = 0; l < L; ++l) {
            if (arch_type == ARCH_MLP) {
                if (loop_depth > 1u) {
                    for (uint32_t r = 0; r < loop_depth; ++r) {
                        std::vector<double> x_next(static_cast<size_t>(N) * H, 0.0);
                        for (uint32_t n = 0; n < N; ++n) {
                            for (uint32_t h = 0; h < H; ++h) {
                                double bias_h = (r == 0u) ? b_blk[l][h] : b_loop[l][(r - 1u) * H + h];
                                double gate_h = g_loop[l][r * H + h];
                                double acc = bias_h;
                                for (uint32_t k = 0; k < H; ++k) acc += x[n * H + k] * W_blk[l][h * H + k];
                                x_next[n * H + h] = x[n * H + h] + gate_h * (acc * sigmoid_d(acc));
                            }
                        }
                        x.swap(x_next);
                    }
                    continue;
                }
                std::vector<double> x_next(static_cast<size_t>(N) * H, 0.0);
                for (uint32_t n = 0; n < N; ++n) {
                    for (uint32_t h = 0; h < H; ++h) {
                        double acc = b_blk[l][h];
                        for (uint32_t k = 0; k < H; ++k) acc += x[n * H + k] * W_blk[l][h * H + k];
                        x_next[n * H + h] = acc * sigmoid_d(acc);
                    }
                }
                x.swap(x_next);
                continue;
            }
            std::vector<double> blk_proj(static_cast<size_t>(N) * 3u * H, 0.0);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t o = 0; o < 3u * H; ++o) {
                    double acc = b_blk[l][o];
                    for (uint32_t k = 0; k < H; ++k) acc += x[n * H + k] * W_blk[l][o * H + k];
                    blk_proj[n * 3u * H + o] = acc;
                }
            }
            std::vector<double> x_next(static_cast<size_t>(N) * H, 0.0);
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t h = 0; h < H; ++h) {
                    double h_state = h0_all[(l * B + b) * H + h];
                    for (uint32_t t = 0; t < T; ++t) {
                        uint32_t tb = t * B + b;
                        double h_in = (dones[tb] != 0.0) ? 0.0 : h_state;
                        double z = sigmoid_d(blk_proj[tb * 3u * H + h]);
                        double h_tilde = std::tanh(blk_proj[tb * 3u * H + H + h]);
                        h_state = (1.0 - z) * h_in + z * h_tilde;
                        double g = sigmoid_d(blk_proj[tb * 3u * H + 2u * H + h]);
                        x_next[tb * H + h] = g * h_state + (1.0 - g) * x[tb * H + h];
                    }
                }
            }
            x.swap(x_next);
        }

        // 2b. Optional Asymmetric CTDE Critic MLP: c_obs -> FC1+SiLU -> FC2+SiLU
        std::vector<double> c_feat;
        if (c_obs_dim > 0u) {
            std::vector<double> c_h1(static_cast<size_t>(N) * H, 0.0);
            c_feat.assign(static_cast<size_t>(N) * H, 0.0);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t h = 0; h < H; ++h) {
                    double acc = b_c_fc1[h];
                    for (uint32_t d = 0; d < c_obs_dim; ++d) acc += c_obs[n * c_obs_dim + d] * W_c_fc1[h * c_obs_dim + d];
                    c_h1[n * H + h] = acc * sigmoid_d(acc);
                }
                for (uint32_t h = 0; h < H; ++h) {
                    double acc = b_c_fc2[h];
                    for (uint32_t k = 0; k < H; ++k) acc += c_h1[n * H + k] * W_c_fc2[h * H + k];
                    c_feat[n * H + h] = acc * sigmoid_d(acc);
                }
            }
        }
        const double* crit_in = (c_obs_dim > 0u) ? c_feat.data() : x.data();

        // 3. Actor & Critic Heads + Unified PPO / KL-PPO / BC Loss
        std::vector<double> head(static_cast<size_t>(N) * O, 0.0);
        std::vector<double> values(N, 0.0);
        double total_loss = 0.0;
        const double half_log_2pi = 0.5 * std::log(2.0 * M_PI);
        const bool is_cont = mp_is_continuous(act_spec.action_type);
        const bool is_tanh = (act_spec.action_type == ACT_CONTINUOUS_TANH);

        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t o = 0; o < O; ++o) {
                double acc = b_actor[o];
                for (uint32_t h = 0; h < H; ++h) acc += x[i * H + h] * W_actor[o * H + h];
                head[i * O + o] = acc;
            }
            double v_acc = b_critic[0];
            for (uint32_t h = 0; h < H; ++h) v_acc += crit_in[i * H + h] * W_critic[h];
            values[i] = v_acc;

            double new_lp = 0.0;
            double ent    = 0.0;
            double ref_kl = 0.0;

            if (is_cont) {
                uint32_t D = act_spec.action_branches;
                for (uint32_t d = 0; d < D; ++d) {
                    double mu = head[i * O + d];
                    double ls = std::clamp(log_std[d], -4.0, 1.5);
                    double inv_s = std::exp(-ls);
                    double raw_a = actions_f64[i * D + d];
                    double log_det = 0.0;
                    if (is_tanh) {
                        double ac = std::clamp(raw_a, -0.99991, 0.99991);
                        raw_a = 0.5 * std::log((1.0 + ac) / (1.0 - ac));
                        double ax = std::fabs(raw_a);
                        log_det = 2.0 * (std::log(2.0) - ax - std::log(1.0 + std::exp(-2.0 * ax)));
                    }
                    double u = (raw_a - mu) * inv_s;
                    new_lp += -0.5 * u * u - ls - half_log_2pi - log_det;
                    ent    += ls + 0.5 + half_log_2pi;
                    if (kl_coef > 0.0) {
                        double mu_r = ref_logits[i * O + d];
                        double ls_r = std::clamp(ref_log_std[d], -4.0, 1.5);
                        double var  = std::exp(2.0 * ls);
                        double inv_vr = std::exp(-2.0 * ls_r);
                        double diff = mu - mu_r;
                        ref_kl += (ls_r - ls + 0.5 * (var + diff * diff) * inv_vr - 0.5);
                    }
                }
            } else {
                uint32_t K = act_spec.action_branches;
                uint32_t off = 0;
                for (uint32_t br = 0; br < K; ++br) {
                    uint32_t bs = act_spec.branch_sizes[br];
                    bool any_legal = false;
                    if (use_mask) {
                        for (uint32_t a = 0; a < bs; ++a) if (masks[i * O + off + a]) any_legal = true;
                    }
                    bool apply_m = use_mask && any_legal;

                    double max_l = -1e30;
                    for (uint32_t a = 0; a < bs; ++a) {
                        if (!apply_m || masks[i * O + off + a]) max_l = std::max(max_l, head[i * O + off + a]);
                    }
                    double sum_e = 0.0;
                    for (uint32_t a = 0; a < bs; ++a) {
                        if (!apply_m || masks[i * O + off + a]) sum_e += std::exp(head[i * O + off + a] - max_l);
                    }
                    double lse = max_l + std::log(sum_e);

                    double rlse = 0.0;
                    if (kl_coef > 0.0) {
                        double rmax = -1e30;
                        for (uint32_t a = 0; a < bs; ++a) {
                            if (!apply_m || masks[i * O + off + a]) rmax = std::max(rmax, ref_logits[i * O + off + a]);
                        }
                        double rsum = 0.0;
                        for (uint32_t a = 0; a < bs; ++a) {
                            if (!apply_m || masks[i * O + off + a]) rsum += std::exp(ref_logits[i * O + off + a] - rmax);
                        }
                        rlse = rmax + std::log(rsum);
                    }

                    int32_t chosen = actions_i32[i * K + br];
                    for (uint32_t a = 0; a < bs; ++a) {
                        if (apply_m && !masks[i * O + off + a]) continue;
                        double lp = head[i * O + off + a] - lse;
                        double pr = std::exp(lp);
                        ent -= pr * lp;
                        if (static_cast<int32_t>(a) == chosen) new_lp += lp;
                        if (kl_coef > 0.0) {
                            double rlp = ref_logits[i * O + off + a] - rlse;
                            ref_kl += pr * (lp - rlp);
                        }
                    }
                    off += bs;
                }
            }

            if (bc_mode) {
                total_loss += (-new_lp - ent_coef * ent);
            } else {
                double log_ratio = std::clamp(new_lp - old_lp[i], -20.0, 20.0);
                double ratio = std::exp(log_ratio);
                double pg1 = -adv[i] * ratio;
                double pg2 = -adv[i] * std::clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef);
                double pg_loss = std::max(pg1, pg2);

                double ov = use_symlog ? symlog_d(old_val[i]) : old_val[i];
                double rt = use_symlog ? symlog_d(ret[i])     : ret[i];
                double vd = v_acc - rt;
                double vl1 = vd * vd;
                double vc = ov + std::clamp(v_acc - ov, -clip_coef, clip_coef);
                double vdc = vc - rt;
                double vl2 = vdc * vdc;
                double vf_loss = 0.5 * std::max(vl1, vl2);

                total_loss += (pg_loss + kl_coef * ref_kl - ent_coef * ent + vf_coef * vf_loss);
            }
        }

        if (out_head) *out_head = std::move(head);
        if (out_values) *out_values = std::move(values);
        return total_loss / static_cast<double>(N);
    }
};

struct GradCheckRow {
    std::string name;
    size_t      count;
    double      max_abs;
    double      max_rel;
    double      rel_l2;
};

static GradCheckRow check_tensor_fd(
    const char* name,
    const float* gpu_grad,
    std::vector<double>& cpu_param,
    const CpuFp64Net& ref,
    double grad_mul = 1.0,
    uint32_t rows = 1u,
    uint32_t cols = 0u,
    uint32_t gpu_col_stride = 0u
) {
    const double eps = 1e-4;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double diff_sq = 0.0;
    double ref_sq  = 0.0;
    for (size_t i = 0; i < cpu_param.size(); ++i) {
        size_t gi = i;
        if (gpu_col_stride > 0u && cols > 0u) {
            size_t r = i / cols;
            size_t c = i % cols;
            gi = r * gpu_col_stride + c;
        }
        (void)rows;
        double orig = cpu_param[i];
        cpu_param[i] = orig + eps;
        double lp = ref.forward_loss();
        cpu_param[i] = orig - eps;
        double lm = ref.forward_loss();
        cpu_param[i] = orig;

        double num_g = (lp - lm) / (2.0 * eps);
        double gpu_g = static_cast<double>(gpu_grad[gi]) * grad_mul;
        double diff  = std::fabs(gpu_g - num_g);
        double denom = std::max({std::fabs(gpu_g), std::fabs(num_g), 1e-4});
        double rel   = diff / denom;
        if (diff > max_abs) max_abs = diff;
        if (rel  > max_rel) max_rel = rel;
        diff_sq += diff * diff;
        ref_sq  += num_g * num_g;
    }
    double rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-8);
    return {name, cpu_param.size(), max_abs, max_rel, rel_l2};
}

// The network a gradient check runs on. Matched is the shape the fused training kernels are written for (hidden
// size 32, sequences of 16 steps; 5 sequences leave their second 64-row tile part empty), with or without them.
enum class GradNet { Small, Matched, MatchedFused, MatchedFastScan };

static bool run_single_gradcheck(
    const MetalCtx& ctx,
    const char* label,
    const ActionSpec& act_spec,
    const ConvSpec& conv_spec,
    bool use_mask,
    bool use_symlog,
    uint32_t critic_obs_dim,
    float kl_coef,
    bool bc_mode,
    bool use_fp16,
    double rel_thresh,
    uint32_t arch_type = ARCH_MINGRU,
    const EntitySpec& entity_spec = EntitySpec{},
    GradNet net_kind = GradNet::Small,
    uint32_t loop_depth = 1u
) {
    std::printf("\n====================================================================\n");
    std::printf("  GRADCHECK [%s | %s]\n", label, use_fp16 ? "FP16 Mixed" : "FP32 Full");
    const bool matched = (net_kind != GradNet::Small);
    std::printf("====================================================================\n");

    const uint32_t obs_dim    = conv_spec.enabled()
        ? (conv_spec.c_in * conv_spec.h_in * conv_spec.w_in + conv_spec.flat_dim)
        : (entity_spec.enabled() ? (entity_spec.ego_dim + entity_spec.max_entities * entity_spec.ent_dim) : 8u);
    const uint32_t H          = matched ? 32u : (loop_depth > 1u && use_fp16) ? 64u : ((conv_spec.enabled() || entity_spec.enabled()) ? 8u : 16u);
    const uint32_t L          = matched ? 3u : (loop_depth > 1u || conv_spec.enabled() || entity_spec.enabled()) ? 1u : 2u;
    const uint32_t O          = act_spec.actor_out_dim;
    const uint32_t act_stride = act_spec.action_stride();
    const uint32_t T          = matched ? 16u : (conv_spec.enabled() || entity_spec.enabled()) ? 4u : 16u;
    const uint32_t B          = matched ? 5u : (conv_spec.enabled() || entity_spec.enabled()) ? 2u : 4u;
    const uint32_t N          = T * B;
    const bool     is_cont    = mp_is_continuous(act_spec.action_type);
    const bool     is_tanh    = (act_spec.action_type == ACT_CONTINUOUS_TANH);

    PufferNet net;
    net.init(ctx, obs_dim, H, L, act_spec, 0u, T, B, 2026ULL, use_fp16, !use_fp16, conv_spec, use_symlog, critic_obs_dim, arch_type, false, entity_spec, loop_depth);
    const bool fused     = (net_kind == GradNet::MatchedFused);
    const bool fast_scan = (net_kind == GradNet::MatchedFastScan);
    if ((fused && !net.can_fuse_train_bwd()) || (fast_scan && !net.can_fuse_fast_scan())) {
        std::printf("Result [%s]: FAIL (this network cannot use the fused training kernels)\n", label);
        return false;
    }
    net.fused_train_fwd = fused || fast_scan;
    net.fused_train_bwd = fused || fast_scan;
    net.fused_scan      = fast_scan;

    Arena aux;
    Tensor t_obs_f32, t_cobs_f32, t_h0_f32, t_act, t_masks, t_old_lp, t_old_val, t_dones, t_adv, t_ret;
    Tensor t_ref_logits, t_ref_log_std, t_partials, t_metrics;
    aux.reg(t_obs_f32,     {N, net.obs_dim_pad});
    aux.reg(t_cobs_f32,    {N, std::max(4u, net.critic_obs_pad)});
    aux.reg(t_h0_f32,      {L, B, H});
    aux.reg(t_act,         {N, act_stride}, sizeof(uint32_t));
    aux.reg(t_masks,       {N, O},          sizeof(uint8_t));
    aux.reg(t_old_lp,      {N});
    aux.reg(t_old_val,     {N});
    aux.reg(t_dones,       {N});
    aux.reg(t_adv,         {N});
    aux.reg(t_ret,         {N});
    aux.reg(t_ref_logits,  {N, O});
    aux.reg(t_ref_log_std, {std::max(1u, act_spec.log_std_dim())});
    aux.reg(t_partials,    {128u * 21u});
    aux.reg_bytes(t_metrics, sizeof(PpoMetricsBuf));
    aux.finalize(ctx.device, "gradcheck_aux");

    Pcg32 rng;
    pcg32_seed(&rng, 987654321ULL + act_spec.action_type * 1009ULL
                   + (conv_spec.enabled() ? 7777ULL : 0ULL)
                   + critic_obs_dim * 313ULL + (kl_coef > 0.0f ? 5555ULL : 0ULL)
                   + (bc_mode ? 8888ULL : 0ULL), 111ULL);
    auto rand_sym = [&]() -> float { return pcg32_uniform(&rng) * 2.0f - 1.0f; };

    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t d = 0; d < obs_dim; ++d) t_obs_f32.host_ptr[n * net.obs_dim_pad + d] = rand_sym() * 0.7f;
        if (entity_spec.enabled()) {
            // Mix active entity counts across rows (0, 1, 2, ..., K active) to verify masked & empty paths
            uint32_t active_k = n % (entity_spec.max_entities + 1u);
            for (uint32_t e = 0; e < entity_spec.max_entities; ++e) {
                uint32_t m_idx = entity_spec.ego_dim + e * entity_spec.ent_dim + (entity_spec.ent_dim - 1u);
                t_obs_f32.host_ptr[n * net.obs_dim_pad + m_idx] = (e < active_k) ? 1.0f : 0.0f;
            }
        }
        for (uint32_t d = obs_dim; d < net.obs_dim_pad; ++d) t_obs_f32.host_ptr[n * net.obs_dim_pad + d] = 0.0f;
        if (critic_obs_dim > 0u) {
            for (uint32_t d = 0; d < critic_obs_dim; ++d) t_cobs_f32.host_ptr[n * net.critic_obs_pad + d] = rand_sym() * 0.7f;
            for (uint32_t d = critic_obs_dim; d < net.critic_obs_pad; ++d) t_cobs_f32.host_ptr[n * net.critic_obs_pad + d] = 0.0f;
        }
    }
    for (size_t i = 0; i < t_h0_f32.numel; ++i) t_h0_f32.host_ptr[i] = rand_sym() * 0.5f;
    for (size_t i = 0; i < t_ref_logits.numel; ++i) t_ref_logits.host_ptr[i] = rand_sym() * 0.6f;
    for (size_t i = 0; i < t_ref_log_std.numel; ++i) t_ref_log_std.host_ptr[i] = -0.25f + 0.3f * rand_sym();

    if (conv_spec.enabled()) {
        for (size_t i = 0; i < net.b_c1.numel; ++i) net.b_c1.host_ptr[i] = rand_sym() * 0.2f;
        for (size_t i = 0; i < net.b_c2.numel; ++i) net.b_c2.host_ptr[i] = rand_sym() * 0.2f;
    }
    if (entity_spec.enabled()) {
        for (size_t i = 0; i < net.b_ent.numel; ++i) net.b_ent.host_ptr[i] = rand_sym() * 0.2f;
        for (size_t i = 0; i < net.b_q.numel;   ++i) net.b_q.host_ptr[i]   = rand_sym() * 0.2f;
        for (size_t i = 0; i < net.b_kv.numel;  ++i) net.b_kv.host_ptr[i]  = rand_sym() * 0.2f;
    }
    if (critic_obs_dim > 0u) {
        for (size_t i = 0; i < net.b_c_fc1.numel; ++i) net.b_c_fc1.host_ptr[i] = rand_sym() * 0.2f;
        for (size_t i = 0; i < net.b_c_fc2.numel; ++i) net.b_c_fc2.host_ptr[i] = rand_sym() * 0.2f;
    }
    for (size_t i = 0; i < net.W_actor.numel; ++i)  net.W_actor.host_ptr[i]  = rand_sym() * 0.4f;
    for (size_t i = 0; i < net.b_actor.numel; ++i)  net.b_actor.host_ptr[i]  = rand_sym() * 0.2f;
    for (size_t i = 0; i < net.b_critic.numel; ++i) net.b_critic.host_ptr[i] = rand_sym() * 0.2f;
    for (size_t i = 0; i < net.b_enc.numel; ++i)    net.b_enc.host_ptr[i]    = rand_sym() * 0.2f;
    if (is_cont) {
        for (uint32_t d = 0; d < act_spec.action_branches; ++d) net.log_std.host_ptr[d] = -0.3f + 0.4f * rand_sym();
    }
    for (uint32_t l = 0; l < L; ++l) {
        for (size_t i = 0; i < net.layers[l].b_blk.numel; ++i) net.layers[l].b_blk.host_ptr[i] = rand_sym() * 0.25f;
        if (net.is_looped_mlp()) {
            for (size_t i = 0; i < net.layers[l].b_loop.numel; ++i) net.layers[l].b_loop.host_ptr[i] = rand_sym() * 0.25f;
            for (size_t i = 0; i < net.layers[l].g_loop.numel; ++i) net.layers[l].g_loop.host_ptr[i] = 0.45f + 0.35f * rand_sym();
        }
    }

    if (use_fp16) {
        net.sync_weights_to_fp16(ctx);
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            uint32_t oc = static_cast<uint32_t>(t_obs_f32.numel);
            [enc setBuffer:t_obs_f32.buf offset:t_obs_f32.offset_bytes atIndex:0];
            [enc setBuffer:net.t_obs.buf offset:net.t_obs.offset_bytes atIndex:1];
            [enc setBytes:&oc length:sizeof(oc) atIndex:2];
            dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), oc);
            if (critic_obs_dim > 0u) {
                uint32_t cc = static_cast<uint32_t>(N * net.critic_obs_pad);
                [enc setBuffer:t_cobs_f32.buf  offset:t_cobs_f32.offset_bytes  atIndex:0];
                [enc setBuffer:net.t_c_obs.buf offset:net.t_c_obs.offset_bytes atIndex:1];
                [enc setBytes:&cc length:sizeof(cc) atIndex:2];
                dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), cc);
            }
            uint32_t hc = static_cast<uint32_t>(t_h0_f32.numel);
            [enc setBuffer:t_h0_f32.buf     offset:t_h0_f32.offset_bytes     atIndex:0];
            [enc setBuffer:net.t_h0_all.buf offset:net.t_h0_all.offset_bytes atIndex:1];
            [enc setBytes:&hc length:sizeof(hc) atIndex:2];
            dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), hc);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    } else {
        std::memcpy(net.t_obs.host_ptr, t_obs_f32.host_ptr, t_obs_f32.byte_size());
        if (critic_obs_dim > 0u) {
            std::memcpy(net.t_c_obs.host_ptr, t_cobs_f32.host_ptr, static_cast<size_t>(N) * net.critic_obs_pad * sizeof(float));
        }
        std::memcpy(net.t_h0_all.host_ptr, t_h0_f32.host_ptr, t_h0_f32.byte_size());
    }

    for (uint32_t i = 0; i < N; ++i) t_dones.host_ptr[i] = 0.0f;
    if (T >= 16u && B >= 4u) {
        t_dones.host_ptr[0u * B + 1u]  = 1.0f;
        t_dones.host_ptr[5u * B + 0u]  = 1.0f;
        t_dones.host_ptr[7u * B + 2u]  = 1.0f;
        t_dones.host_ptr[11u * B + 3u] = 1.0f;
        t_dones.host_ptr[15u * B + 1u] = 1.0f;
    } else {
        t_dones.host_ptr[2u * B + 1u] = 1.0f;
    }

    for (uint32_t i = 0; i < N; ++i) {
        if (is_cont) {
            for (uint32_t d = 0; d < act_spec.action_branches; ++d) {
                t_act.host_ptr[i * act_stride + d] = is_tanh ? std::tanh(rand_sym() * 1.1f) : (rand_sym() * 0.9f);
            }
        } else {
            uint32_t off = 0u;
            for (uint32_t br = 0; br < act_spec.action_branches; ++br) {
                uint32_t bs = act_spec.branch_sizes[br];
                std::vector<uint32_t> legal_list;
                for (uint32_t a = 0; a < bs; ++a) {
                    uint8_t lg = 1u;
                    if (use_mask && a > 0u && ((i + a + br) % 3u == 0u)) lg = 0u;
                    t_masks.u8_ptr()[i * O + off + a] = lg;
                    if (lg) legal_list.push_back(a);
                }
                t_act.i32_ptr()[i * act_stride + br] = static_cast<int32_t>(legal_list[pcg32_bounded(&rng, static_cast<uint32_t>(legal_list.size()))]);
                off += bs;
            }
        }
        t_adv.host_ptr[i] = rand_sym() * 1.5f;
        t_ret.host_ptr[i] = use_symlog ? (rand_sym() * 40.0f) : (rand_sym() * 1.5f);
    }

    CpuFp64Net ref{};
    ref.obs_dim = obs_dim; ref.c_obs_dim = critic_obs_dim; ref.enc_in_dim = net.enc_in_dim;
    ref.H = H; ref.L = L; ref.O = O; ref.T = T; ref.B = B; ref.N = N;
    ref.arch_type = arch_type;
    ref.act_spec = act_spec; ref.conv = conv_spec; ref.entity = entity_spec;
    ref.use_mask = use_mask; ref.use_symlog = use_symlog; ref.bc_mode = bc_mode;
    ref.loop_depth = net.loop_depth;
    ref.clip_coef = 0.2; ref.vf_coef = 0.5; ref.ent_coef = 0.02; ref.kl_coef = static_cast<double>(kl_coef);

    auto copy_f32_to_f64 = [](const Tensor& t) {
        std::vector<double> v(t.numel);
        for (size_t i = 0; i < t.numel; ++i) v[i] = static_cast<double>(t.host_ptr[i]);
        return v;
    };
    if (conv_spec.enabled()) {
        ref.W_c1.resize(static_cast<size_t>(conv_spec.c1) * conv_spec.k1());
        for (uint32_t oc = 0; oc < conv_spec.c1; ++oc)
            for (uint32_t k = 0; k < conv_spec.k1(); ++k)
                ref.W_c1[oc * conv_spec.k1() + k] = static_cast<double>(net.W_c1.host_ptr[oc * conv_spec.k1_pad() + k]);
        ref.b_c1 = copy_f32_to_f64(net.b_c1);
        ref.W_c2.resize(static_cast<size_t>(conv_spec.c2) * conv_spec.k2());
        for (uint32_t oc = 0; oc < conv_spec.c2; ++oc)
            for (uint32_t k = 0; k < conv_spec.k2(); ++k)
                ref.W_c2[oc * conv_spec.k2() + k] = static_cast<double>(net.W_c2.host_ptr[oc * conv_spec.k2_pad() + k]);
        ref.b_c2 = copy_f32_to_f64(net.b_c2);
    }
    if (entity_spec.enabled()) {
        const uint32_t Dm = entity_spec.embed_dim;
        ref.W_ent.resize(static_cast<size_t>(Dm) * entity_spec.ent_dim);
        for (uint32_t r = 0; r < Dm; ++r)
            for (uint32_t c = 0; c < entity_spec.ent_dim; ++c)
                ref.W_ent[r * entity_spec.ent_dim + c] = static_cast<double>(net.W_ent.host_ptr[r * entity_spec.ent_pad() + c]);
        ref.b_ent = copy_f32_to_f64(net.b_ent);
        if (entity_spec.self_attn) {
            ref.W_sa_qkv = copy_f32_to_f64(net.W_sa_qkv);
            ref.b_sa_qkv = copy_f32_to_f64(net.b_sa_qkv);
            ref.W_sa_out = copy_f32_to_f64(net.W_sa_out);
            ref.b_sa_out = copy_f32_to_f64(net.b_sa_out);
        }
        ref.W_q.resize(static_cast<size_t>(Dm) * entity_spec.ego_dim);
        for (uint32_t r = 0; r < Dm; ++r)
            for (uint32_t c = 0; c < entity_spec.ego_dim; ++c)
                ref.W_q[r * entity_spec.ego_dim + c] = static_cast<double>(net.W_q.host_ptr[r * entity_spec.ego_pad() + c]);
        ref.b_q  = copy_f32_to_f64(net.b_q);
        ref.W_kv = copy_f32_to_f64(net.W_kv);
        ref.b_kv = copy_f32_to_f64(net.b_kv);
    }
    ref.W_enc.resize(static_cast<size_t>(H) * net.enc_in_dim);
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t d = 0; d < net.enc_in_dim; ++d) {
            ref.W_enc[h * net.enc_in_dim + d] = static_cast<double>(net.W_enc.host_ptr[h * net.enc_in_pad + d]);
        }
    }
    ref.b_enc = copy_f32_to_f64(net.b_enc);
    ref.W_blk.resize(L); ref.b_blk.resize(L);
    ref.b_loop.resize(L); ref.g_loop.resize(L);
    for (uint32_t l = 0; l < L; ++l) {
        ref.W_blk[l] = copy_f32_to_f64(net.layers[l].W_blk);
        ref.b_blk[l] = copy_f32_to_f64(net.layers[l].b_blk);
        if (net.is_looped_mlp()) {
            ref.b_loop[l] = copy_f32_to_f64(net.layers[l].b_loop);
            ref.g_loop[l] = copy_f32_to_f64(net.layers[l].g_loop);
        }
    }
    ref.W_actor  = copy_f32_to_f64(net.W_actor);
    ref.b_actor  = copy_f32_to_f64(net.b_actor);
    ref.log_std  = copy_f32_to_f64(net.log_std);
    if (critic_obs_dim > 0u) {
        ref.W_c_fc1.resize(static_cast<size_t>(H) * critic_obs_dim);
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t d = 0; d < critic_obs_dim; ++d)
                ref.W_c_fc1[h * critic_obs_dim + d] = static_cast<double>(net.W_c_fc1.host_ptr[h * net.critic_obs_pad + d]);
        ref.b_c_fc1 = copy_f32_to_f64(net.b_c_fc1);
        ref.W_c_fc2 = copy_f32_to_f64(net.W_c_fc2);
        ref.b_c_fc2 = copy_f32_to_f64(net.b_c_fc2);
    }
    ref.W_critic = copy_f32_to_f64(net.W_critic);
    ref.b_critic = copy_f32_to_f64(net.b_critic);

    ref.obs.resize(static_cast<size_t>(N) * obs_dim);
    for (uint32_t n = 0; n < N; ++n)
        for (uint32_t d = 0; d < obs_dim; ++d)
            ref.obs[n * obs_dim + d] = static_cast<double>(t_obs_f32.host_ptr[n * net.obs_dim_pad + d]);
    if (critic_obs_dim > 0u) {
        ref.c_obs.resize(static_cast<size_t>(N) * critic_obs_dim);
        for (uint32_t n = 0; n < N; ++n)
            for (uint32_t d = 0; d < critic_obs_dim; ++d)
                ref.c_obs[n * critic_obs_dim + d] = static_cast<double>(t_cobs_f32.host_ptr[n * net.critic_obs_pad + d]);
    }
    ref.h0_all      = copy_f32_to_f64(t_h0_f32);
    ref.dones       = copy_f32_to_f64(t_dones);
    ref.masks.assign(t_masks.u8_ptr(), t_masks.u8_ptr() + N * O);
    if (is_cont) ref.actions_f64 = copy_f32_to_f64(t_act);
    else ref.actions_i32.assign(t_act.i32_ptr(), t_act.i32_ptr() + N * act_stride);
    ref.adv         = copy_f32_to_f64(t_adv);
    ref.ret         = copy_f32_to_f64(t_ret);
    ref.ref_logits  = copy_f32_to_f64(t_ref_logits);
    ref.ref_log_std = copy_f32_to_f64(t_ref_log_std);
    ref.old_lp.assign(N, 0.0);
    ref.old_val.assign(N, 0.0);

    std::vector<double> init_head, init_values;
    (void)ref.forward_loss(&init_head, &init_values);

    const double half_log_2pi = 0.5 * std::log(2.0 * M_PI);
    for (uint32_t i = 0; i < N; ++i) {
        double cur_lp = 0.0;
        if (is_cont) {
            uint32_t D = act_spec.action_branches;
            for (uint32_t d = 0; d < D; ++d) {
                double ls = std::clamp(ref.log_std[d], -4.0, 1.5);
                double raw_a = ref.actions_f64[i * D + d];
                double log_det = 0.0;
                if (is_tanh) {
                    double ac = std::clamp(raw_a, -0.99991, 0.99991);
                    raw_a = 0.5 * std::log((1.0 + ac) / (1.0 - ac));
                    double ax = std::fabs(raw_a);
                    log_det = 2.0 * (std::log(2.0) - ax - std::log(1.0 + std::exp(-2.0 * ax)));
                }
                double u = (raw_a - init_head[i * O + d]) * std::exp(-ls);
                cur_lp += -0.5 * u * u - ls - half_log_2pi - log_det;
            }
        } else {
            uint32_t K = act_spec.action_branches;
            uint32_t off = 0;
            for (uint32_t br = 0; br < K; ++br) {
                uint32_t bs = act_spec.branch_sizes[br];
                double max_l = -1e30;
                for (uint32_t a = 0; a < bs; ++a) if (!use_mask || ref.masks[i * O + off + a]) max_l = std::max(max_l, init_head[i * O + off + a]);
                double se = 0.0;
                for (uint32_t a = 0; a < bs; ++a) if (!use_mask || ref.masks[i * O + off + a]) se += std::exp(init_head[i * O + off + a] - max_l);
                cur_lp += init_head[i * O + off + static_cast<uint32_t>(ref.actions_i32[i * K + br])] - (max_l + std::log(se));
                off += bs;
            }
        }
        double lp_off = ((i % 4u) == 0u) ? 0.35 : (((i % 4u) == 1u) ? -0.35 : 0.05);
        t_old_lp.host_ptr[i] = static_cast<float>(cur_lp - lp_off);
        ref.old_lp[i] = static_cast<double>(t_old_lp.host_ptr[i]);

        double v_off = ((i % 3u) == 0u) ? 0.35 : 0.05;
        double ov_raw = init_values[i] - v_off;
        if (use_symlog) ov_raw = std::copysign(std::exp(std::min(std::fabs(ov_raw), 20.0)) - 1.0, ov_raw);
        t_old_val.host_ptr[i] = static_cast<float>(ov_raw);
        ref.old_val[i] = static_cast<double>(t_old_val.host_ptr[i]);
    }

    PpoMetricsBuf* mb = t_metrics.ptr<PpoMetricsBuf>();
    mb->adv_mean = 0.0f;
    mb->adv_inv_std = 1.0f;

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        net.encode_train_forward(cmd, t_dones);
        {
            const float gs = use_fp16 ? 1.0f : (1.0f / static_cast<float>(N));
            PpoLossParams pp{};
            pp.N               = N;
            pp.actor_out_dim   = O;
            pp.actor_out_pad   = net.actor_out_pad;
            pp.normalize_adv   = 0u;
            pp.action_type     = act_spec.action_type;
            pp.action_branches = act_spec.action_branches;
            pp.use_action_mask = use_mask ? 1u : 0u;
            pp.use_symlog      = use_symlog ? 1u : 0u;
            pp.clip_coef       = 0.2f;
            pp.vf_coef         = 0.5f;
            pp.ent_coef        = 0.02f;
            pp.grad_scale      = gs;
            pp.kl_coef         = kl_coef;
            for (uint32_t k = 0; k < MAX_ACT_BRANCHES; ++k) pp.branch_sizes[k] = act_spec.branch_sizes[k];

            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (bc_mode) {
                [enc setBuffer:net.t_logits.buf   offset:net.t_logits.offset_bytes   atIndex:0];
                [enc setBuffer:t_act.buf          offset:t_act.offset_bytes          atIndex:1];
                [enc setBuffer:net.t_d_logits.buf offset:net.t_d_logits.offset_bytes atIndex:2];
                [enc setBuffer:net.t_d_values.buf offset:net.t_d_values.offset_bytes atIndex:3];
                [enc setBuffer:t_partials.buf     offset:t_partials.offset_bytes     atIndex:4];
                [enc setBuffer:net.log_std.buf    offset:net.log_std.offset_bytes    atIndex:5];
                [enc setBytes:&pp length:sizeof(pp) atIndex:6];
                [enc setBuffer:t_masks.buf        offset:t_masks.offset_bytes        atIndex:7];
                dispatch_groups(enc, ctx.pso(use_fp16 ? "bc_loss_grad_p1_f16" : "bc_loss_grad_p1"), 128u, 256u);
            } else {
                [enc setBuffer:net.t_logits.buf    offset:net.t_logits.offset_bytes    atIndex:0];
                [enc setBuffer:net.t_values.buf    offset:net.t_values.offset_bytes    atIndex:1];
                [enc setBuffer:t_act.buf           offset:t_act.offset_bytes           atIndex:2];
                [enc setBuffer:t_old_lp.buf        offset:t_old_lp.offset_bytes        atIndex:3];
                [enc setBuffer:t_old_val.buf       offset:t_old_val.offset_bytes       atIndex:4];
                [enc setBuffer:t_adv.buf           offset:t_adv.offset_bytes           atIndex:5];
                [enc setBuffer:t_ret.buf           offset:t_ret.offset_bytes           atIndex:6];
                [enc setBuffer:t_metrics.buf       offset:t_metrics.offset_bytes       atIndex:7];
                [enc setBuffer:net.t_d_logits.buf  offset:net.t_d_logits.offset_bytes  atIndex:8];
                [enc setBuffer:net.t_d_values.buf  offset:net.t_d_values.offset_bytes  atIndex:9];
                [enc setBuffer:t_partials.buf      offset:t_partials.offset_bytes      atIndex:10];
                [enc setBuffer:net.log_std.buf     offset:net.log_std.offset_bytes     atIndex:11];
                [enc setBytes:&pp length:sizeof(pp) atIndex:12];
                [enc setBuffer:t_masks.buf         offset:t_masks.offset_bytes         atIndex:13];
                [enc setBuffer:t_ref_logits.buf    offset:t_ref_logits.offset_bytes    atIndex:14];
                [enc setBuffer:t_ref_log_std.buf   offset:t_ref_log_std.offset_bytes   atIndex:15];
                dispatch_groups(enc, ctx.pso(use_fp16 ? "ppo_loss_grad_p1_f16" : "ppo_loss_grad_p1"), 128u, 256u);
            }

            [enc setBuffer:t_partials.buf    offset:t_partials.offset_bytes    atIndex:0];
            [enc setBuffer:t_metrics.buf     offset:t_metrics.offset_bytes     atIndex:1];
            [enc setBuffer:net.d_log_std.buf offset:net.d_log_std.offset_bytes atIndex:2];
            [enc setBytes:&pp length:sizeof(pp) atIndex:3];
            dispatch_groups(enc, ctx.pso("ppo_loss_metrics_finalize"), 1u, 128u);
            [enc endEncoding];
        }
        net.encode_train_backward(cmd, t_dones);
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    double cpu_loss = ref.forward_loss();
    double gpu_loss = bc_mode
        ? (static_cast<double>(mb->pg_loss) - 0.02 * static_cast<double>(mb->ent_loss))
        : (static_cast<double>(mb->pg_loss) - 0.02 * static_cast<double>(mb->ent_loss) + 0.5 * static_cast<double>(mb->vf_loss));
    double fwd_diff = std::fabs(cpu_loss - gpu_loss);
    std::printf("Forward Loss Parity: CPU fp64 = %.8f | GPU = %.8f | |diff| = %.3e\n",
                cpu_loss, gpu_loss, fwd_diff);

    std::vector<GradCheckRow> rows;
    if (conv_spec.enabled()) {
        rows.push_back(check_tensor_fd("W_c1 (Conv2D)", net.dW_c1.host_ptr, ref.W_c1, ref, 1.0, conv_spec.c1, conv_spec.k1(), conv_spec.k1_pad()));
        rows.push_back(check_tensor_fd("b_c1 (Conv2D)", net.db_c1.host_ptr, ref.b_c1, ref));
        rows.push_back(check_tensor_fd("W_c2 (Conv2D)", net.dW_c2.host_ptr, ref.W_c2, ref, 1.0, conv_spec.c2, conv_spec.k2(), conv_spec.k2_pad()));
        rows.push_back(check_tensor_fd("b_c2 (Conv2D)", net.db_c2.host_ptr, ref.b_c2, ref));
    }
    if (entity_spec.enabled()) {
        const uint32_t Dm = entity_spec.embed_dim;
        rows.push_back(check_tensor_fd("W_ent (Entity)", net.dW_ent.host_ptr, ref.W_ent, ref, 1.0, Dm, entity_spec.ent_dim, entity_spec.ent_pad()));
        rows.push_back(check_tensor_fd("b_ent (Entity)", net.db_ent.host_ptr, ref.b_ent, ref));
        if (entity_spec.self_attn) {
            rows.push_back(check_tensor_fd("W_sa_qkv (SA)", net.dW_sa_qkv.host_ptr, ref.W_sa_qkv, ref));
            rows.push_back(check_tensor_fd("b_sa_qkv (SA)", net.db_sa_qkv.host_ptr, ref.b_sa_qkv, ref));
            rows.push_back(check_tensor_fd("W_sa_out (SA)", net.dW_sa_out.host_ptr, ref.W_sa_out, ref));
            rows.push_back(check_tensor_fd("b_sa_out (SA)", net.db_sa_out.host_ptr, ref.b_sa_out, ref));
        }
        rows.push_back(check_tensor_fd("W_q   (Entity)", net.dW_q.host_ptr,   ref.W_q,   ref, 1.0, Dm, entity_spec.ego_dim, entity_spec.ego_pad()));
        rows.push_back(check_tensor_fd("b_q   (Entity)", net.db_q.host_ptr,   ref.b_q,   ref));
        rows.push_back(check_tensor_fd("W_kv  (Entity)", net.dW_kv.host_ptr,  ref.W_kv,  ref));
        rows.push_back(check_tensor_fd("b_kv  (Entity)", net.db_kv.host_ptr,  ref.b_kv,  ref));
    }
    rows.push_back(check_tensor_fd("W_enc", net.dW_enc.host_ptr, ref.W_enc, ref, 1.0, H, net.enc_in_dim, net.enc_in_pad));
    rows.push_back(check_tensor_fd("b_enc", net.db_enc.host_ptr, ref.b_enc, ref));
    for (uint32_t l = 0; l < L; ++l) {
        char n1[32], n2[32];
        std::snprintf(n1, sizeof(n1), "L%u.W_blk(%s)", l, arch_type == ARCH_MLP ? "MLP" : "MG+HW");
        std::snprintf(n2, sizeof(n2), "L%u.b_blk(%s)", l, arch_type == ARCH_MLP ? "MLP" : "MG+HW");
        rows.push_back(check_tensor_fd(n1, net.d_layers[l].W_blk.host_ptr, ref.W_blk[l], ref));
        rows.push_back(check_tensor_fd(n2, net.d_layers[l].b_blk.host_ptr, ref.b_blk[l], ref));
        if (net.is_looped_mlp()) {
            char nb[32], ng[32];
            std::snprintf(nb, sizeof(nb), "L%u.b_loop(R=%u)", l, net.loop_depth);
            std::snprintf(ng, sizeof(ng), "L%u.g_loop(R=%u)", l, net.loop_depth);
            rows.push_back(check_tensor_fd(nb, net.d_layers[l].b_loop.host_ptr, ref.b_loop[l], ref));
            rows.push_back(check_tensor_fd(ng, net.d_layers[l].g_loop.host_ptr, ref.g_loop[l], ref));
        }
    }
    rows.push_back(check_tensor_fd("W_actor",  net.dW_actor.host_ptr,  ref.W_actor,  ref));
    rows.push_back(check_tensor_fd("b_actor",  net.db_actor.host_ptr,  ref.b_actor,  ref));
    if (is_cont) {
        rows.push_back(check_tensor_fd("log_std", net.d_log_std.host_ptr, ref.log_std, ref));
    }
    if (critic_obs_dim > 0u) {
        rows.push_back(check_tensor_fd("W_c_fc1 (CTDE)", net.dW_c_fc1.host_ptr, ref.W_c_fc1, ref, 1.0, H, critic_obs_dim, net.critic_obs_pad));
        rows.push_back(check_tensor_fd("b_c_fc1 (CTDE)", net.db_c_fc1.host_ptr, ref.b_c_fc1, ref));
        rows.push_back(check_tensor_fd("W_c_fc2 (CTDE)", net.dW_c_fc2.host_ptr, ref.W_c_fc2, ref));
        rows.push_back(check_tensor_fd("b_c_fc2 (CTDE)", net.db_c_fc2.host_ptr, ref.b_c_fc2, ref));
    }
    rows.push_back(check_tensor_fd("W_critic", net.dW_critic.host_ptr, ref.W_critic, ref));
    rows.push_back(check_tensor_fd("b_critic", net.db_critic.host_ptr, ref.b_critic, ref));
    if (arch_type == ARCH_MINGRU) {
        rows.push_back(check_tensor_fd("d_h0", net.t_d_h0_all.host_ptr, ref.h0_all, ref,
                                       use_fp16 ? (1.0 / static_cast<double>(N)) : 1.0));
    }
    if (!use_fp16) {
        rows.push_back(check_tensor_fd("d_obs", net.t_d_obs.host_ptr, ref.obs, ref, 1.0, N, obs_dim, net.obs_dim_pad));
        if (critic_obs_dim > 0u) {
            rows.push_back(check_tensor_fd("d_c_obs (CTDE)", net.t_d_c_obs.host_ptr, ref.c_obs, ref, 1.0, N, critic_obs_dim, net.critic_obs_pad));
        }
    }

    std::printf("%-16s %8s %12s %12s %12s %8s\n", "Tensor", "Elems", "MaxAbsErr", "MaxRelErr", "RelL2Err", "Status");
    std::printf("------------------------------------------------------------------------\n");
    double worst_metric = 0.0;
    bool all_pass = (fwd_diff < (use_fp16 ? 1e-2 : 1e-4));
    if (fused && net.fused_dispatches < 1u + L) {  // one forward dispatch and one backward dispatch per layer
        std::printf("the fused training kernels DID NOT RUN (%u dispatches)\n", net.fused_dispatches);
        all_pass = false;
    }
    for (const auto& r : rows) {
        double metric = use_fp16 ? r.rel_l2 : r.max_rel;
        bool ok = use_fp16 ? (r.rel_l2 < rel_thresh && r.max_abs < 3e-3) : (r.max_rel < rel_thresh);
        if (!ok) all_pass = false;
        worst_metric = std::max(worst_metric, metric);
        std::printf("%-16s %8zu %12.3e %12.3e %12.3e %8s\n",
                    r.name.c_str(), r.count, r.max_abs, r.max_rel, r.rel_l2, ok ? "PASS" : "FAIL");
    }
    std::printf("------------------------------------------------------------------------\n");
    std::printf("Result [%s | %s]: %s (worst %s = %.3e)\n",
                label, use_fp16 ? "FP16" : "FP32",
                all_pass ? "PASS" : "FAIL",
                use_fp16 ? "rel_l2" : "max_rel", worst_metric);
    return all_pass;
}

static inline float test_f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16u;
    uint32_t exp  = (h >> 10u) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant != 0u) {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1u; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23u) | (mant << 13u);
        } else {
            bits = sign;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static bool verify_sgm_multitile(const MetalCtx& ctx) {
    // Verify fused 64x64 8-simdgroup sgm_64x64_bias_silu_f16 across multi-tile non-multiple-of-64 M=137, N=128, K=132
    const uint32_t M = 137u, N = 128u, K = 132u;
    Arena a;
    Tensor A_f32, B_f32, A_f16, B_f16, bias, C_f16, Pre_f16;
    a.reg(A_f32,   {M, K});
    a.reg(B_f32,   {N, K});
    a.reg(A_f16,   {M, K}, sizeof(uint16_t));
    a.reg(B_f16,   {N, K}, sizeof(uint16_t));
    a.reg(bias,    {N});
    a.reg(C_f16,   {M, N}, sizeof(uint16_t));
    a.reg(Pre_f16, {M, N}, sizeof(uint16_t));
    a.finalize(ctx.device, "sgm_verify");

    Pcg32 rng;
    pcg32_seed(&rng, 0xCAFEBABEULL, 77ULL);
    auto rf = [&]() { return (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.25f; };
    for (size_t i = 0; i < A_f32.numel; ++i) A_f32.host_ptr[i] = rf();
    for (size_t i = 0; i < B_f32.numel; ++i) B_f32.host_ptr[i] = rf();
    for (size_t i = 0; i < bias.numel;  ++i) bias.host_ptr[i]  = rf();

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        uint32_t cntA = M * K, cntB = N * K;
        [enc setBuffer:A_f32.buf offset:A_f32.offset_bytes atIndex:0];
        [enc setBuffer:A_f16.buf offset:A_f16.offset_bytes atIndex:1];
        [enc setBytes:&cntA length:sizeof(cntA) atIndex:2];
        dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), cntA);

        [enc setBuffer:B_f32.buf offset:B_f32.offset_bytes atIndex:0];
        [enc setBuffer:B_f16.buf offset:B_f16.offset_bytes atIndex:1];
        [enc setBytes:&cntB length:sizeof(cntB) atIndex:2];
        dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), cntB);

        SgmGemmParams sp{M, N, K, 1u};
        [enc setBuffer:A_f16.buf   offset:A_f16.offset_bytes   atIndex:0];
        [enc setBuffer:B_f16.buf   offset:B_f16.offset_bytes   atIndex:1];
        [enc setBuffer:bias.buf    offset:bias.offset_bytes    atIndex:2];
        [enc setBuffer:C_f16.buf   offset:C_f16.offset_bytes   atIndex:3];
        [enc setBuffer:Pre_f16.buf offset:Pre_f16.offset_bytes atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        dispatch_groups_2d(enc, ctx.pso("sgm_64x64_bias_silu_f16"), (N + 63u) / 64u, (M + 63u) / 64u, 256u, 1u);

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    const uint16_t* c16 = reinterpret_cast<const uint16_t*>(C_f16.raw_ptr);
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(Pre_f16.raw_ptr);
    double max_c_err = 0.0, max_p_err = 0.0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k)
                acc += static_cast<double>(A_f32.host_ptr[m * K + k]) * static_cast<double>(B_f32.host_ptr[n * K + k]);
            double u = acc + static_cast<double>(bias.host_ptr[n]);
            double ref_c = u * sigmoid_d(u);
            max_p_err = std::max(max_p_err, std::fabs(static_cast<double>(test_f16_to_f32(p16[m * N + n])) - acc));
            max_c_err = std::max(max_c_err, std::fabs(static_cast<double>(test_f16_to_f32(c16[m * N + n])) - ref_c));
        }
    }
    bool ok = (max_c_err < 3e-3) && (max_p_err < 3e-3);
    std::printf("\n====================================================================\n");
    std::printf("  SGM MULTI-TILE PARITY [sgm_64x64_bias_silu_f16 M=%u,N=%u,K=%u]: "
                "max_pre=%.3e | max_out=%.3e | %s\n", M, N, K, max_p_err, max_c_err, ok ? "PASS" : "FAIL");
    std::printf("====================================================================\n");
    return ok;
}

static bool verify_sgm_bwd_multitile(const MetalCtx& ctx) {
    // 1. sgm_64x64_dx_f16 mode=3 (accum + fused SiLU bwd) at M=137, N=128, K=76 (multi-tile, non-mult-of-64)
    // 2. sgm_splitk_dw_db_f16 (32x32, split_k=8) at M=5, N=64, K=257, dy_stride=8
    // 3. sgm_64x64_dw_db_f16  (64x64, split_k=4) at M=128, N=128, K=257, dy_stride=128
    Pcg32 rng;
    pcg32_seed(&rng, 0x12345678ULL, 999ULL);
    auto rf = [&]() { return (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.2f; };
    bool all_ok = true;

    // Test 1: sgm_64x64_dx_f16 mode 3
    {
        const uint32_t M = 137u, N = 128u, K = 76u;
        Arena a;
        Tensor dY32, W32, Acc32, Pre32, bias, dY16, W16, Acc16, Pre16, Out16;
        a.reg(dY32, {M, K}); a.reg(W32, {K, N}); a.reg(Acc32, {M, N}); a.reg(Pre32, {M, N}); a.reg(bias, {N});
        a.reg(dY16, {M, K}, 2); a.reg(W16, {K, N}, 2); a.reg(Acc16, {M, N}, 2); a.reg(Pre16, {M, N}, 2); a.reg(Out16, {M, N}, 2);
        a.finalize(ctx.device, "sgm_dx_verify");
        for (size_t i = 0; i < dY32.numel; ++i) dY32.host_ptr[i] = rf();
        for (size_t i = 0; i < W32.numel;  ++i) W32.host_ptr[i]  = rf();
        for (size_t i = 0; i < Acc32.numel;++i) Acc32.host_ptr[i]= rf();
        for (size_t i = 0; i < Pre32.numel;++i) Pre32.host_ptr[i]= rf();
        for (size_t i = 0; i < bias.numel; ++i) bias.host_ptr[i] = rf();

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            auto cast = [&](const Tensor& s, const Tensor& d) {
                uint32_t c = static_cast<uint32_t>(s.numel);
                [enc setBuffer:s.buf offset:s.offset_bytes atIndex:0];
                [enc setBuffer:d.buf offset:d.offset_bytes atIndex:1];
                [enc setBytes:&c length:sizeof(c) atIndex:2];
                dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), c);
            };
            cast(dY32, dY16); cast(W32, W16); cast(Acc32, Acc16); cast(Pre32, Pre16);
            SgmDxParams p{M, N, K, K, 3u, 0u};
            [enc setBuffer:dY16.buf  offset:dY16.offset_bytes  atIndex:0];
            [enc setBuffer:W16.buf   offset:W16.offset_bytes   atIndex:1];
            [enc setBuffer:Acc16.buf offset:Acc16.offset_bytes atIndex:2];
            [enc setBuffer:Pre16.buf offset:Pre16.offset_bytes atIndex:3];
            [enc setBuffer:bias.buf  offset:bias.offset_bytes  atIndex:4];
            [enc setBuffer:Out16.buf offset:Out16.offset_bytes atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            dispatch_groups_2d(enc, ctx.pso("sgm_64x64_dx_f16"), (N + 63u) / 64u, (M + 63u) / 64u, 256u, 1u);
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        }
        const uint16_t* o16 = reinterpret_cast<const uint16_t*>(Out16.raw_ptr);
        double max_err = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double acc = static_cast<double>(Acc32.host_ptr[m * N + n]);
                for (uint32_t k = 0; k < K; ++k)
                    acc += static_cast<double>(dY32.host_ptr[m * K + k]) * static_cast<double>(W32.host_ptr[k * N + n]);
                double u = static_cast<double>(Pre32.host_ptr[m * N + n]) + static_cast<double>(bias.host_ptr[n]);
                double s = sigmoid_d(u);
                double ref = acc * s * (1.0 + u * (1.0 - s));
                max_err = std::max(max_err, std::fabs(static_cast<double>(test_f16_to_f32(o16[m * N + n])) - ref));
            }
        }
        bool ok = (max_err < 3e-3);
        all_ok &= ok;
        std::printf("  SGM BWD DX PARITY [mode=3 M=%u,N=%u,K=%u]: max_err=%.3e | %s\n", M, N, K, max_err, ok ? "PASS" : "FAIL");
    }

    // Test 2 (32x32 Split-K, non-mult-4 M=5, dy_stride=8) & Test 3 (64x64 Split-K, M=128, N=128)
    for (int t = 0; t < 2; ++t) {
        const bool use64 = (t == 1);
        const uint32_t M = use64 ? 128u : 5u;
        const uint32_t N = use64 ? 128u : 64u;
        const uint32_t K = 257u;
        const uint32_t dy_s = use64 ? 128u : 8u;
        const uint32_t sk = use64 ? 4u : 8u;
        const float sc = 1.0f / static_cast<float>(K);

        Arena a;
        Tensor dY32, X32, dY16, X16, dW_part, db_part, dW, db;
        a.reg(dY32, {K, dy_s}); a.reg(X32, {K, N});
        a.reg(dY16, {K, dy_s}, 2); a.reg(X16, {K, N}, 2);
        a.reg(dW_part, {sk, M * N}); a.reg(db_part, {sk, M});
        a.reg(dW, {M, N}); a.reg(db, {M});
        a.finalize(ctx.device, "sgm_dw_verify");
        for (size_t i = 0; i < dY32.numel; ++i) dY32.host_ptr[i] = rf();
        for (size_t i = 0; i < X32.numel;  ++i) X32.host_ptr[i]  = rf();

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            uint32_t c1 = static_cast<uint32_t>(dY32.numel), c2 = static_cast<uint32_t>(X32.numel);
            [enc setBuffer:dY32.buf offset:dY32.offset_bytes atIndex:0];
            [enc setBuffer:dY16.buf offset:dY16.offset_bytes atIndex:1];
            [enc setBytes:&c1 length:sizeof(c1) atIndex:2];
            dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), c1);
            [enc setBuffer:X32.buf offset:X32.offset_bytes atIndex:0];
            [enc setBuffer:X16.buf offset:X16.offset_bytes atIndex:1];
            [enc setBytes:&c2 length:sizeof(c2) atIndex:2];
            dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), c2);

            SgmDwParams p{M, N, K, dy_s, sk, 1u, sc, 0u};
            uint32_t tile = use64 ? 64u : 32u;
            [enc setBuffer:dY16.buf    offset:dY16.offset_bytes    atIndex:0];
            [enc setBuffer:X16.buf     offset:X16.offset_bytes     atIndex:1];
            [enc setBuffer:dW_part.buf offset:dW_part.offset_bytes atIndex:2];
            [enc setBuffer:db_part.buf offset:db_part.offset_bytes atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            dispatch_groups_3d(enc, ctx.pso(use64 ? "sgm_64x64_dw_db_f16" : "sgm_splitk_dw_db_f16"),
                               (N + tile - 1u) / tile, (M + tile - 1u) / tile, sk, use64 ? 256u : 128u);

            [enc setBuffer:dW_part.buf offset:dW_part.offset_bytes atIndex:0];
            [enc setBuffer:db_part.buf offset:db_part.offset_bytes atIndex:1];
            [enc setBuffer:dW.buf      offset:dW.offset_bytes      atIndex:2];
            [enc setBuffer:db.buf      offset:db.offset_bytes      atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            dispatch_1d(enc, ctx.pso("sgm_splitk_dw_reduce"), M * N + M, 256u);
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        }
        double max_dw = 0.0, max_db = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            double bsum = 0.0;
            for (uint32_t k = 0; k < K; ++k) bsum += static_cast<double>(dY32.host_ptr[k * dy_s + m]);
            max_db = std::max(max_db, std::fabs(static_cast<double>(db.host_ptr[m]) - bsum * sc));
            for (uint32_t n = 0; n < N; ++n) {
                double wsum = 0.0;
                for (uint32_t k = 0; k < K; ++k)
                    wsum += static_cast<double>(dY32.host_ptr[k * dy_s + m]) * static_cast<double>(X32.host_ptr[k * N + n]);
                max_dw = std::max(max_dw, std::fabs(static_cast<double>(dW.host_ptr[m * N + n]) - wsum * sc));
            }
        }
        bool ok = (max_dw < 1e-3 && max_db < 1e-3);
        all_ok &= ok;
        std::printf("  SGM SPLIT-K dW+db [%s M=%u,N=%u,K=%u,sk=%u]: max_dW=%.3e | max_db=%.3e | %s\n",
                    use64 ? "64x64" : "32x32", M, N, K, sk, max_dw, max_db, ok ? "PASS" : "FAIL");
    }
    return all_ok;
}

// A fresh net has zero biases, which would hide a kernel that adds the wrong bias or none: give it small
// random ones (same seed -> same biases) and refresh the fp16 copy of the weights.
static void randomize_biases(const MetalCtx& ctx, PufferNet& net, uint64_t seed) {
    Pcg32 rng;
    pcg32_seed(&rng, seed, 2222ULL);
    auto fill = [&](const Tensor& t) {
        for (size_t i = 0; i < t.numel; ++i) t.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.25f;
    };
    fill(net.b_enc);
    for (uint32_t l = 0; l < net.num_layers; ++l) {
        fill(net.layers[l].b_blk);
        if (net.is_looped_mlp()) {
            fill(net.layers[l].b_loop);
            for (size_t i = 0; i < net.layers[l].g_loop.numel; ++i)
                net.layers[l].g_loop.host_ptr[i] = 0.35f + 0.5f * pcg32_uniform(&rng);
        }
    }
    fill(net.b_actor);
    fill(net.b_critic);
    net.sync_weights_to_fp16(ctx);
}

static bool verify_fused_mlp_rollout(const MetalCtx& ctx) {
    // Verify SRAM-Pinned Zero-DRAM Fused Rollout (H=64 & H=128, L=2 R=1 AND L=1 R=3 looped-depth, obs_rms=ON, symlog=ON)
    // directly against unfused norm_obs + encode_rollout_mlp_in_enc + encode_rollout_heads_sample / boot!
    bool all_ok = true;
    for (int cfg_i = 0; cfg_i < 4; ++cfg_i) {
        const uint32_t H       = ((cfg_i & 1) == 0) ? 64u : 128u;
        const uint32_t L       = (cfg_i < 2) ? 2u : 1u;
        const uint32_t R_loop  = (cfg_i < 2) ? 1u : 3u;
        const uint32_t B       = ((cfg_i & 1) == 0) ? 131u : 73u; // deliberately non-multiple of tile size!
        const uint32_t obs_dim = ((cfg_i & 1) == 0) ? 37u : 45u;
        const ActionSpec as    = ((cfg_i & 1) == 0) ? ActionSpec::discrete(5u) : ActionSpec::continuous_tanh(3u);
        const uint32_t act_str = as.action_stride();

        PufferNet net;
        net.init(ctx, obs_dim, H, L, as, B, 0u, 0u, 7777ULL + cfg_i, true, false, ConvSpec{}, true, 0u, ARCH_MLP, false, EntitySpec{}, R_loop);
        net.has_obs_rms = true;
        randomize_biases(ctx, net, 31337ULL + cfg_i);

        if (cfg_i == 2) {
            // Also verify v10 checkpoint round-trip for looped-depth R=3!
            const std::string ckpt_tmp = "/tmp/mp_loop_v10_roundtrip.ckpt";
            CheckpointHeader phdr{};
            PufferNet net_ld;
            net_ld.init(ctx, obs_dim, H, L, as, 0u, 0u, 0u, 111ULL, false, false, ConvSpec{}, true, 0u, ARCH_MLP, false, EntitySpec{}, R_loop);
            bool ck_ok = net.save_checkpoint(ckpt_tmp) &&
                         PufferNet::peek_checkpoint(ckpt_tmp, phdr) &&
                         phdr.version == 10u && phdr.loop_depth == R_loop &&
                         net_ld.load_checkpoint(ckpt_tmp) &&
                         std::memcmp(net.weights_arena.buf.contents, net_ld.weights_arena.buf.contents, net.weights_arena.total_bytes) == 0;
            std::remove(ckpt_tmp.c_str());
            all_ok &= ck_ok;
            std::printf("  CHECKPOINT V10 ROUNDTRIP [H=%u L=%u R=%u]: %s\n", H, L, R_loop, ck_ok ? "PASS" : "FAIL");
        }

        Pcg32 rng;
        pcg32_seed(&rng, 55555ULL + cfg_i, 1111ULL);
        for (uint32_t d = 0; d < obs_dim; ++d) {
            net.rms_mean.host_ptr[d]    = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.5f;
            net.rms_inv_std.host_ptr[d] = 0.5f + pcg32_uniform(&rng);
        }

        Arena aux;
        Tensor obs32, obs16, masks, rng_ref, rng_fus, act_ref, act_fus, lp_ref, lp_fus, val_ref, val_fus, boot_ref, boot_fus;
        aux.reg(obs32,    {B, net.obs_dim_pad});
        aux.reg(obs16,    {B, net.obs_dim_pad}, sizeof(uint16_t));
        aux.reg(masks,    {B, net.actor_out_dim}, sizeof(uint8_t));
        aux.reg(rng_ref,  {B}, sizeof(Pcg32));
        aux.reg(rng_fus,  {B}, sizeof(Pcg32));
        aux.reg(act_ref,  {B, act_str}, sizeof(uint32_t));
        aux.reg(act_fus,  {B, act_str}, sizeof(uint32_t));
        aux.reg(lp_ref,   {B}); aux.reg(lp_fus,   {B});
        aux.reg(val_ref,  {B}); aux.reg(val_fus,  {B});
        aux.reg(boot_ref, {B}); aux.reg(boot_fus, {B});
        aux.finalize(ctx.device, "fused_rollout_verify");

        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t d = 0; d < obs_dim; ++d)
                obs32.host_ptr[b * net.obs_dim_pad + d] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 2.0f;
            for (uint32_t d = obs_dim; d < net.obs_dim_pad; ++d)
                obs32.host_ptr[b * net.obs_dim_pad + d] = 999.0f; // verify obs_rms zeros padding!
            Pcg32 er;
            pcg32_seed(&er, 98765ULL + b * 17ULL, b + 3u);
            rng_ref.ptr<Pcg32>()[b] = er;
            rng_fus.ptr<Pcg32>()[b] = er;
        }
        std::memset(masks.raw_ptr, 1, masks.byte_size());

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            uint32_t cnt = B * net.obs_dim_pad;
            [enc setBuffer:obs32.buf offset:obs32.offset_bytes atIndex:0];
            [enc setBuffer:obs16.buf offset:obs16.offset_bytes atIndex:1];
            [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
            dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), cnt);

            // Reference unfused rollout (norm_obs -> encode_rollout_mlp_in_enc -> heads_sample & boot)
            BiasActParams bp{B, obs_dim, net.obs_dim_pad, 1.0f};
            [enc setBuffer:obs16.buf           offset:obs16.offset_bytes           atIndex:0];
            [enc setBuffer:net.r_obs_work.buf  offset:net.r_obs_work.offset_bytes  atIndex:1];
            [enc setBuffer:net.rms_mean.buf    offset:net.rms_mean.offset_bytes    atIndex:2];
            [enc setBuffer:net.rms_inv_std.buf offset:net.rms_inv_std.offset_bytes atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            dispatch_2d(enc, net.pso_norm_obs_f16, net.obs_dim_pad, B, 32u, 8u);

            const Tensor* xf = net.encode_rollout_mlp_in_enc(enc, net.r_obs_work.buf, net.r_obs_work.offset_bytes);
            net.encode_rollout_heads_sample(enc, xf, rng_ref.buf, rng_ref.offset_bytes,
                                            act_ref.buf, act_ref.offset_bytes, lp_ref.buf, lp_ref.offset_bytes,
                                            val_ref.buf, val_ref.offset_bytes, masks.buf, masks.offset_bytes, false, false);
            net.encode_rollout_critic_boot(enc, xf, boot_ref.buf, boot_ref.offset_bytes);

            // SRAM-Pinned Zero-DRAM Fused Mega-Kernel rollout + boot
            net.encode_rollout_mlp_fused_sample(enc, obs16.buf, obs16.offset_bytes, rng_fus.buf, rng_fus.offset_bytes,
                                                act_fus.buf, act_fus.offset_bytes, lp_fus.buf, lp_fus.offset_bytes,
                                                val_fus.buf, val_fus.offset_bytes, masks.buf, masks.offset_bytes, true, false, false);
            net.encode_rollout_mlp_fused_boot(enc, obs16.buf, obs16.offset_bytes, boot_fus.buf, boot_fus.offset_bytes, true);
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        }

        double max_val = 0.0, max_boot = 0.0, max_lp = 0.0, max_act = 0.0;
        uint32_t mismatches = 0u;
        for (uint32_t b = 0; b < B; ++b) {
            max_val  = std::max(max_val,  std::fabs(static_cast<double>(val_ref.host_ptr[b])  - static_cast<double>(val_fus.host_ptr[b])));
            max_boot = std::max(max_boot, std::fabs(static_cast<double>(boot_ref.host_ptr[b]) - static_cast<double>(boot_fus.host_ptr[b])));
            max_lp   = std::max(max_lp,   std::fabs(static_cast<double>(lp_ref.host_ptr[b])   - static_cast<double>(lp_fus.host_ptr[b])));
            if (mp_is_continuous(as.action_type)) {
                for (uint32_t d = 0; d < act_str; ++d) {
                    max_act = std::max(max_act, std::fabs(static_cast<double>(act_ref.host_ptr[b * act_str + d]) -
                                                          static_cast<double>(act_fus.host_ptr[b * act_str + d])));
                }
            } else {
                if (act_ref.i32_ptr()[b] != act_fus.i32_ptr()[b]) mismatches++;
            }
        }
        bool ok = (max_val < 2e-3 && max_boot < 2e-3 && max_lp < 3e-3 && max_act < 2e-3 && mismatches == 0u);
        all_ok &= ok;
        std::printf("  SRAM FUSED ROLLOUT [H=%u L=%u R=%u B=%u %s+rms+symlog]: val=%.2e | boot=%.2e | lp=%.2e | act=%.2e | mis=%u | %s\n",
                    H, L, R_loop, B, as.describe().c_str(), max_val, max_boot, max_lp, max_act, mismatches, ok ? "PASS" : "FAIL");
    }
    return all_ok;
}

// One FlashPPO parity case: B rollout columns, T steps, a minibatch of MB columns starting at mb_off in the permutation.
struct FlashParityCase {
    const char* label;
    uint32_t    hid, B, T, MB, mb_off, obs_dim, num_slices;
    ActionSpec  as;
    bool        use_mask, use_rms, use_symlog, contiguous;
    bool        specialized = false;  // H=64 only: the trainer's pipeline with the case's shape as function constants
    uint32_t    seed        = 0;      // weights and data; a specialized case shares its generic twin's
    uint32_t    loop_depth  = 1u;
};

static std::vector<FlashParityCase> flash_parity_cases() {
    std::vector<FlashParityCase> cases;
    // Small cases: obs norm + symlog + shuffled perm, N_mb = 72 and 99 (not multiples of the 32-sample tile).
    for (int cfg_i = 0; cfg_i < 4; ++cfg_i) {
        const bool disc = (cfg_i % 2 == 0);
        cases.push_back({"rms+symlog+perm", (cfg_i < 2) ? 64u : 128u, 16u, disc ? 8u : 9u, disc ? 9u : 11u, 3u,
                         disc ? 37u : 18u, disc ? 4u : 5u,
                         disc ? ActionSpec::discrete(5u) : ActionSpec::continuous_tanh(3u), disc, true, true, false});
    }
    // The benchmark configs' shapes at the default 40 slices (each leaves some slices without tiles): A = squared,
    // one contiguous minibatch; B = duel_arena self-play, 2nd minibatch, action mask; C = breakout, 2nd minibatch.
    cases.push_back({"A-shape contiguous", 64u, 256u, 16u, 256u, 0u,   16u, 40u, ActionSpec::discrete(4u), false, false, false, true});
    cases.push_back({"B-shape perm+mask",  64u, 512u, 16u, 128u, 128u, 14u, 40u, ActionSpec::discrete(5u), true,  false, false, false});
    cases.push_back({"C-shape perm",       64u, 256u, 32u, 128u, 128u, 37u, 40u, ActionSpec::discrete(3u), false, false, false, false});
    // Obs wider than 40 (stride-64 path: the tile is reloaded in stage 5 instead of kept).
    cases.push_back({"wide obs perm+rms",  64u, 256u, 8u,  128u, 128u, 61u, 40u, ActionSpec::discrete(6u), false, true,  false, false});
    // Two masked branches, N_mb = 99: the CPU's chunks end in row counts that are not multiples of 4.
    static constexpr uint32_t kTwoBranches[2] = {3u, 4u};
    cases.push_back({"2 branches perm+mask", 64u, 16u, 9u, 11u, 3u, 18u, 5u, ActionSpec::multi_discrete(kTwoBranches, 2u),
                     true, true, true, false});
    // Looped-depth SRAM residual MLP (R=3) across H=64 & H=128, discrete+mask & continuous_tanh (also gets specialized!).
    for (int cfg_i = 0; cfg_i < 4; ++cfg_i) {
        const bool disc = (cfg_i % 2 == 0);
        FlashParityCase lc{"loop_R3+rms+symlog", (cfg_i < 2) ? 64u : 128u, 16u, disc ? 8u : 9u, disc ? 9u : 11u, 3u,
                           disc ? 37u : 18u, disc ? 4u : 5u,
                           disc ? ActionSpec::discrete(5u) : ActionSpec::continuous_tanh(3u), disc, true, true, false};
        lc.loop_depth = 3u;
        cases.push_back(lc);
    }
    // puffer_breakout obs_dim=118 (K=120 <= 128) across R=1, 2, 4 (40 slices, multi-tile O(R) zero-recompute + CpuPpo split).
    for (uint32_t ld : {1u, 2u, 4u}) {
        FlashParityCase kd{"k120_breakout_disc", 64u, 256u, 16u, 128u, 128u, 118u, 40u, ActionSpec::discrete(3u), false, true, false, false};
        kd.loop_depth = ld;
        cases.push_back(kd);
    }
    FlashParityCase kc{"k120_cont_R2", 64u, 16u, 9u, 11u, 3u, 118u, 5u, ActionSpec::continuous_tanh(3u), false, true, true, false};
    kc.loop_depth = 2u;
    cases.push_back(kc);
    // Seeds are fixed per case, so adding a case leaves the others' data unchanged. That matters: the clipped
    // PPO losses are discontinuous, and an input with a sample right at a clip boundary can flip its branch between
    // FlashPPO's fp16 activations and the fp32 reference, which this tolerance does not cover.
    for (size_t i = 0; i < cases.size(); ++i) cases[i].seed = static_cast<uint32_t>(i);
    // Keep the small normalized Breakout fixtures alongside the multi-tile ones. The R=4
    // case catches CPU inputs missing the post-normalization fp16 rounding in the GPU gather.
    for (uint32_t depth : {1u, 2u, 4u}) {
        const uint32_t seed = depth == 1u ? 13u : (depth == 2u ? 14u : 15u);
        cases.push_back({"k120_breakout_small", 64u, 32u, 8u, 16u, 8u, 118u, 8u,
                         ActionSpec::discrete(3u), false, true, false, false, false, seed, depth});
    }
    // Every H=64 case again, on the same data, through the specialized pipeline the trainer uses.
    const size_t generic_count = cases.size();
    for (size_t i = 0; i < generic_count; ++i) {
        if (cases[i].hid != 64u) continue;
        FlashParityCase spec = cases[i];
        spec.specialized = true;
        cases.push_back(spec);
    }
    return cases;
}

static bool verify_flash_ppo_gradcheck(const MetalCtx& ctx) {
    // Verify SRAM-Fused FlashPPO (adv_stats_perm_p1 + flash_ppo_train_h64_f16 + flash_ppo_reduce)
    // directly against unfused FP16 PPO (gather + norm_obs + encode_train_forward + ppo_loss_grad_p1_f16 + encode_train_backward)
    // on Discrete+Mask and ContinuousTanh, with and without obs norm + symlog, shuffled perm or contiguous minibatch.
    bool all_ok = true;
    const std::vector<FlashParityCase> cases = flash_parity_cases();
    CpuPpo cpu(3u, 64u);  // small chunks, so the cases' few hundred samples still spread over the threads
    for (uint32_t cfg_i = 0; cfg_i < cases.size(); ++cfg_i) {
        const FlashParityCase& c = cases[cfg_i];
        const uint32_t HID     = c.hid;
        const uint32_t B       = c.B;
        const uint32_t T       = c.T;
        const uint32_t MB      = c.MB;
        const uint32_t N_mb    = T * MB;
        const uint32_t obs_dim = c.obs_dim;
        const ActionSpec as    = c.as;
        const uint32_t O       = as.actor_out_dim;
        const uint32_t act_str = as.action_stride();
        const bool use_mask    = c.use_mask;
        const bool is_cont     = mp_is_continuous(as.action_type);
        const uint32_t num_slices = c.num_slices;

        PufferNet net_ref, net_fl;
        net_ref.init(ctx, obs_dim, HID, 1u, as, 0u, T, MB, 4242ULL + c.seed, true, false, ConvSpec{}, c.use_symlog, 0u, ARCH_MLP, false, EntitySpec{}, c.loop_depth);
        net_fl.init (ctx, obs_dim, HID, 1u, as, 0u, T, MB, 4242ULL + c.seed, true, false, ConvSpec{}, c.use_symlog, 0u, ARCH_MLP, false, EntitySpec{}, c.loop_depth);
        net_ref.has_obs_rms = c.use_rms;
        net_fl.has_obs_rms  = c.use_rms;
        randomize_biases(ctx, net_ref, 31337ULL + c.seed);
        randomize_biases(ctx, net_fl,  31337ULL + c.seed);

        Pcg32 rng;
        pcg32_seed(&rng, 77777ULL + c.seed, 31415ULL);
        auto rf = [&]() { return (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.7f; };

        for (uint32_t d = 0; d < obs_dim; ++d) {
            float m = rf() * 0.5f, istd = 0.6f + pcg32_uniform(&rng);
            net_ref.rms_mean.host_ptr[d]    = net_fl.rms_mean.host_ptr[d]    = m;
            net_ref.rms_inv_std.host_ptr[d] = net_fl.rms_inv_std.host_ptr[d] = istd;
        }
        // Identical weights (same init seed, same random biases), synced to weights_f16_arena.

        const uint32_t obs_pad = net_ref.obs_dim_pad;
        // The trainer's specialized pipeline, for the cases that test it.
        id<MTLComputePipelineState> pso_spec = nil;
        if (c.specialized) {
            FlashSpec spec;
            spec.obs_dim_pad     = obs_pad;
            spec.actor_out_dim   = O;
            spec.minibatch       = MB;
            spec.loop_depth      = c.loop_depth;
            spec.contiguous      = c.contiguous;
            spec.use_obs_rms     = c.use_rms;
            spec.use_symlog      = c.use_symlog;
            spec.use_action_mask = use_mask;
            spec.lane_loss       = flash_lane_loss(as);
            spec.use_w_trans     = (net_fl.w_enc_t_f16_off != 0u);
            pso_spec = flash_ppo_h64_specialized(ctx, spec);
            if (!pso_spec) {
                std::printf("  FLASHPPO SRAM PARITY [%s spec]: specialized pipeline unavailable | FAIL\n", c.label);
                all_ok = false;
                continue;
            }
        }
        Arena aux;
        Tensor obs32, obs16, actions, old_lp, old_val, dones, adv, ret, masks, perm;
        Tensor mb_act, mb_lp, mb_val, mb_dones, mb_adv, mb_ret, mb_masks;
        Tensor adv_part, ppo_part, met_ref, met_fl, cpu_row;
        aux.reg(obs32,    {T * B, obs_pad});
        aux.reg(obs16,    {T * B, obs_pad}, sizeof(uint16_t));
        aux.reg(actions,  {T * B, act_str}, sizeof(uint32_t));
        aux.reg(old_lp,   {T * B});
        aux.reg(old_val,  {T * B});
        aux.reg(dones,    {T * B});
        aux.reg(adv,      {T * B});
        aux.reg(ret,      {T * B});
        aux.reg(masks,    {T * B, O}, sizeof(uint8_t));
        aux.reg(perm,     {B}, sizeof(uint32_t));
        aux.reg(mb_act,   {N_mb, act_str}, sizeof(uint32_t));
        aux.reg(mb_lp,    {N_mb});
        aux.reg(mb_val,   {N_mb});
        aux.reg(mb_dones, {N_mb});
        aux.reg(mb_adv,   {N_mb});
        aux.reg(mb_ret,   {N_mb});
        aux.reg(mb_masks, {N_mb, O}, sizeof(uint8_t));
        aux.reg(adv_part, {64u * 3u});
        aux.reg(ppo_part, {128u * 21u});
        aux.reg_bytes(met_ref, sizeof(PpoMetricsBuf));
        aux.reg_bytes(met_fl,  sizeof(PpoMetricsBuf));
        aux.reg(cpu_row, {static_cast<uint32_t>(net_fl.weights_arena.total_bytes / sizeof(float)) + 8u});
        aux.finalize(ctx.device, "flash_ppo_verify");

        // Shuffled permutation of [0..B-1] (identity for a contiguous minibatch, which the fused kernel reads unpermuted)
        std::vector<uint32_t> pv(B);
        for (uint32_t b = 0; b < B; ++b) pv[b] = b;
        for (uint32_t b = B - 1u; b > 0u && !c.contiguous; --b) {
            uint32_t j = pcg32_next(&rng) % (b + 1u);
            std::swap(pv[b], pv[j]);
        }
        for (uint32_t b = 0; b < B; ++b) perm.u32_ptr()[b] = pv[b];

        for (uint32_t i = 0; i < T * B; ++i) {
            for (uint32_t d = 0; d < obs_dim; ++d) obs32.host_ptr[i * obs_pad + d] = rf() * 2.0f;
            for (uint32_t d = obs_dim; d < obs_pad; ++d) obs32.host_ptr[i * obs_pad + d] = 123.0f;
            old_lp.host_ptr[i]  = -1.2f + rf() * 0.4f;
            old_val.host_ptr[i] = rf() * 1.5f;
            dones.host_ptr[i]   = 0.0f;
            adv.host_ptr[i]     = rf() * 2.5f;
            ret.host_ptr[i]     = rf() * 3.0f;
            if (is_cont) {
                for (uint32_t d = 0; d < act_str; ++d)
                    actions.host_ptr[i * act_str + d] = std::tanh(rf() * 1.3f);
            } else {
                uint8_t* mr = masks.u8_ptr() + i * O;
                for (uint32_t o = 0; o < O; ++o) mr[o] = 1u;
                const uint32_t masked_out = i % O;
                if (use_mask) mr[masked_out] = 0u; // mask out 1 action per sample!
                // One legal action per branch (with one branch the data are as before: (i + 1) % O).
                uint32_t off = 0;
                for (uint32_t br = 0; br < as.action_branches; ++br) {
                    const uint32_t bs = as.branch_sizes[br];
                    uint32_t chosen = (i + 1u + br) % bs;
                    if (use_mask && off + chosen == masked_out) chosen = (chosen + 1u) % bs;
                    actions.i32_ptr()[i * act_str + br] = static_cast<int32_t>(chosen);
                    off += bs;
                }
            }
        }

        PpoLossParams pp{};
        pp.N               = N_mb;
        pp.action_type     = as.action_type;
        pp.action_branches = as.action_branches;
        pp.actor_out_dim   = O;
        pp.actor_out_pad   = net_ref.actor_out_pad;
        pp.clip_coef       = 0.2f;
        pp.vf_coef         = 0.5f;
        pp.ent_coef        = 0.02f;
        pp.grad_scale      = 1.0f;
        pp.use_action_mask = use_mask ? 1u : 0u;
        pp.use_symlog      = c.use_symlog ? 1u : 0u;
        pp.kl_coef         = 0.0f;
        for (uint32_t k = 0; k < MAX_ACT_BRANCHES; ++k) pp.branch_sizes[k] = as.branch_sizes[k];

        const uint32_t mb_off = c.mb_off; // minibatch offset inside perm
        const uint32_t padded_params = static_cast<uint32_t>(net_fl.weights_arena.total_bytes / sizeof(float));
            FlashPpoParams fp{};
            fp.B_total       = B;
            fp.MB            = MB;
            fp.mb_offset     = mb_off;
            fp.obs_dim       = obs_dim;
            fp.obs_dim_pad   = obs_pad;
            fp.use_obs_rms   = c.use_rms ? 1u : 0u;
            fp.contiguous    = c.contiguous ? 1u : 0u;
            fp.num_slices    = num_slices;
            fp.padded_params = padded_params;
            fp.w_enc_off     = static_cast<uint32_t>(net_fl.W_enc.offset_bytes           >> 2u);
            fp.b_enc_off     = static_cast<uint32_t>(net_fl.b_enc.offset_bytes           >> 2u);
            fp.w_blk_off     = static_cast<uint32_t>(net_fl.layers[0].W_blk.offset_bytes >> 2u);
            fp.b_blk_off     = static_cast<uint32_t>(net_fl.layers[0].b_blk.offset_bytes >> 2u);
            fp.b_loop_off    = net_fl.is_looped_mlp() ? static_cast<uint32_t>(net_fl.layers[0].b_loop.offset_bytes >> 2u) : 0u;
            fp.g_loop_off    = net_fl.is_looped_mlp() ? static_cast<uint32_t>(net_fl.layers[0].g_loop.offset_bytes >> 2u) : 0u;
            fp.w_act_off     = static_cast<uint32_t>(net_fl.W_actor.offset_bytes         >> 2u);
            fp.b_act_off     = static_cast<uint32_t>(net_fl.b_actor.offset_bytes         >> 2u);
            fp.w_crt_off     = static_cast<uint32_t>(net_fl.W_critic.offset_bytes        >> 2u);
            fp.b_crt_off     = static_cast<uint32_t>(net_fl.b_critic.offset_bytes        >> 2u);
            fp.log_std_off   = static_cast<uint32_t>(net_fl.log_std.offset_bytes         >> 2u);
            fp.w_enc_t_off   = net_fl.w_enc_t_f16_off;
            fp.w_blk_t_off   = net_fl.w_blk_t_f16_off;
            fp.loop_depth    = net_fl.loop_depth;

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];

            // Cast obs32 -> obs16
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                uint32_t cnt = static_cast<uint32_t>(obs32.numel);
                [enc setBuffer:obs32.buf offset:obs32.offset_bytes atIndex:0];
                [enc setBuffer:obs16.buf offset:obs16.offset_bytes atIndex:1];
                [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
                dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), cnt);

                // --- Reference Unfused FP16 PPO ---
                GatherParams gp{T, B, MB, obs_dim, obs_pad, HID, 1u, mb_off, act_str, c.use_rms ? 1u : 0u, O, 0u};
                [enc setBuffer:obs16.buf               offset:obs16.offset_bytes               atIndex:0];
                [enc setBuffer:perm.buf                offset:perm.offset_bytes                atIndex:1];
                [enc setBuffer:net_ref.t_obs.buf       offset:net_ref.t_obs.offset_bytes       atIndex:2];
                [enc setBuffer:net_ref.rms_mean.buf    offset:net_ref.rms_mean.offset_bytes    atIndex:3];
                [enc setBuffer:net_ref.rms_inv_std.buf offset:net_ref.rms_inv_std.offset_bytes atIndex:4];
                [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                dispatch_1d(enc, ctx.pso("gather_minibatch_obs_f16"), N_mb * (obs_pad >> 2u));

                [enc setBuffer:actions.buf  offset:actions.offset_bytes  atIndex:0];
                [enc setBuffer:old_lp.buf   offset:old_lp.offset_bytes   atIndex:1];
                [enc setBuffer:old_val.buf  offset:old_val.offset_bytes  atIndex:2];
                [enc setBuffer:dones.buf    offset:dones.offset_bytes    atIndex:3];
                [enc setBuffer:adv.buf      offset:adv.offset_bytes      atIndex:4];
                [enc setBuffer:ret.buf      offset:ret.offset_bytes      atIndex:5];
                [enc setBuffer:perm.buf     offset:perm.offset_bytes     atIndex:6];
                [enc setBuffer:mb_act.buf   offset:mb_act.offset_bytes   atIndex:7];
                [enc setBuffer:mb_lp.buf    offset:mb_lp.offset_bytes    atIndex:8];
                [enc setBuffer:mb_val.buf   offset:mb_val.offset_bytes   atIndex:9];
                [enc setBuffer:mb_dones.buf offset:mb_dones.offset_bytes atIndex:10];
                [enc setBuffer:mb_adv.buf   offset:mb_adv.offset_bytes   atIndex:11];
                [enc setBuffer:mb_ret.buf   offset:mb_ret.offset_bytes   atIndex:12];
                [enc setBytes:&gp length:sizeof(gp) atIndex:13];
                dispatch_1d(enc, ctx.pso("gather_minibatch_scalars"), N_mb);

                if (use_mask) {
                    [enc setBuffer:masks.buf    offset:masks.offset_bytes    atIndex:0];
                    [enc setBuffer:perm.buf     offset:perm.offset_bytes     atIndex:1];
                    [enc setBuffer:mb_masks.buf offset:mb_masks.offset_bytes atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    dispatch_1d(enc, ctx.pso("gather_minibatch_masks"), N_mb * O);
                }

                [enc setBuffer:mb_adv.buf   offset:mb_adv.offset_bytes   atIndex:0];
                [enc setBuffer:adv_part.buf offset:adv_part.offset_bytes atIndex:1];
                [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                dispatch_groups(enc, ctx.pso("adv_stats_p1"), 64u, 256u);

                [enc setBuffer:adv_part.buf offset:adv_part.offset_bytes atIndex:0];
                [enc setBuffer:met_ref.buf  offset:met_ref.offset_bytes  atIndex:1];
                [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                dispatch_groups(enc, ctx.pso("adv_stats_p2"), 1u, 64u);
                [enc endEncoding];
            }

            net_ref.encode_train_forward(cmd, mb_dones);
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:net_ref.t_logits.buf   offset:net_ref.t_logits.offset_bytes   atIndex:0];
                [enc setBuffer:net_ref.t_values.buf   offset:net_ref.t_values.offset_bytes   atIndex:1];
                [enc setBuffer:mb_act.buf             offset:mb_act.offset_bytes             atIndex:2];
                [enc setBuffer:mb_lp.buf              offset:mb_lp.offset_bytes              atIndex:3];
                [enc setBuffer:mb_val.buf             offset:mb_val.offset_bytes             atIndex:4];
                [enc setBuffer:mb_adv.buf             offset:mb_adv.offset_bytes             atIndex:5];
                [enc setBuffer:mb_ret.buf             offset:mb_ret.offset_bytes             atIndex:6];
                [enc setBuffer:met_ref.buf            offset:met_ref.offset_bytes            atIndex:7];
                [enc setBuffer:net_ref.t_d_logits.buf offset:net_ref.t_d_logits.offset_bytes atIndex:8];
                [enc setBuffer:net_ref.t_d_values.buf offset:net_ref.t_d_values.offset_bytes atIndex:9];
                [enc setBuffer:ppo_part.buf           offset:ppo_part.offset_bytes           atIndex:10];
                [enc setBuffer:net_ref.log_std.buf    offset:net_ref.log_std.offset_bytes    atIndex:11];
                [enc setBytes:&pp length:sizeof(pp) atIndex:12];
                [enc setBuffer:mb_masks.buf           offset:mb_masks.offset_bytes           atIndex:13];
                [enc setBuffer:net_ref.t_logits.buf   offset:net_ref.t_logits.offset_bytes   atIndex:14];
                [enc setBuffer:net_ref.log_std.buf    offset:net_ref.log_std.offset_bytes    atIndex:15];
                dispatch_groups(enc, ctx.pso("ppo_loss_grad_p1_f16"), 128u, 256u);

                [enc setBuffer:ppo_part.buf        offset:ppo_part.offset_bytes        atIndex:0];
                [enc setBuffer:met_ref.buf         offset:met_ref.offset_bytes         atIndex:1];
                [enc setBuffer:net_ref.d_log_std.buf offset:net_ref.d_log_std.offset_bytes atIndex:2];
                [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                dispatch_groups(enc, ctx.pso("ppo_loss_metrics_finalize"), 1u, 128u);
                [enc endEncoding];
            }
            net_ref.encode_train_backward(cmd, mb_dones);

            // --- SRAM-Fused FlashPPO ---
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:adv.buf      offset:adv.offset_bytes      atIndex:0];
                [enc setBuffer:perm.buf     offset:perm.offset_bytes     atIndex:1];
                [enc setBuffer:adv_part.buf offset:adv_part.offset_bytes atIndex:2];
                [enc setBytes:&fp length:sizeof(fp) atIndex:3];
                dispatch_groups(enc, ctx.pso("adv_stats_perm_p1"), 64u, 256u);

                [enc setBuffer:adv_part.buf offset:adv_part.offset_bytes atIndex:0];
                [enc setBuffer:met_fl.buf   offset:met_fl.offset_bytes   atIndex:1];
                [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                dispatch_groups(enc, ctx.pso("adv_stats_p2"), 1u, 64u);

                [enc setBuffer:obs16.buf                    offset:obs16.offset_bytes                    atIndex:0];
                [enc setBuffer:actions.buf                  offset:actions.offset_bytes                  atIndex:1];
                [enc setBuffer:old_lp.buf                   offset:old_lp.offset_bytes                   atIndex:2];
                [enc setBuffer:old_val.buf                  offset:old_val.offset_bytes                  atIndex:3];
                [enc setBuffer:adv.buf                      offset:adv.offset_bytes                      atIndex:4];
                [enc setBuffer:ret.buf                      offset:ret.offset_bytes                      atIndex:5];
                [enc setBuffer:masks.buf                    offset:masks.offset_bytes                    atIndex:6];
                [enc setBuffer:perm.buf                     offset:perm.offset_bytes                     atIndex:7];
                [enc setBuffer:net_fl.weights_f16_arena.buf offset:0                                     atIndex:8];
                [enc setBuffer:net_fl.weights_arena.buf     offset:0                                     atIndex:9];
                [enc setBuffer:net_fl.rms_mean.buf          offset:net_fl.rms_mean.offset_bytes          atIndex:10];
                [enc setBuffer:net_fl.rms_inv_std.buf       offset:net_fl.rms_inv_std.offset_bytes       atIndex:11];
                [enc setBuffer:met_fl.buf                   offset:met_fl.offset_bytes                   atIndex:12];
                [enc setBuffer:net_fl.t_dw_partials.buf     offset:net_fl.t_dw_partials.offset_bytes     atIndex:13];
                [enc setBytes:&fp length:sizeof(fp) atIndex:14];
                [enc setBytes:&pp length:sizeof(pp) atIndex:15];
                dispatch_groups(enc, c.specialized ? pso_spec : ctx.pso(net_fl.flash_ppo_kernel()), num_slices,
                                net_fl.flash_ppo_threads());

                [enc setBuffer:net_fl.t_dw_partials.buf offset:net_fl.t_dw_partials.offset_bytes atIndex:0];
                [enc setBuffer:net_fl.grads_arena.buf   offset:0                                  atIndex:1];
                [enc setBuffer:met_fl.buf               offset:met_fl.offset_bytes               atIndex:2];
                [enc setBytes:&fp length:sizeof(fp) atIndex:3];
                [enc setBytes:&pp length:sizeof(pp) atIndex:4];
                [enc setBuffer:net_fl.t_dw_partials.buf offset:net_fl.t_dw_partials.offset_bytes atIndex:5];
                dispatch_1d(enc, ctx.pso("flash_ppo_reduce"), padded_params + 1u, 256u);
                [enc endEncoding];
            }

            [cmd commit];
            [cmd waitUntilCompleted];
        }

        const float* g_ref = reinterpret_cast<const float*>([net_ref.grads_arena.buf contents]);
        const float* g_fl  = reinterpret_cast<const float*>([net_fl.grads_arena.buf contents]);
        double sq_diff = 0.0, sq_ref = 0.0, max_abs = 0.0;
        for (uint32_t i = 0; i < padded_params; ++i) {
            double d = static_cast<double>(g_fl[i]) - static_cast<double>(g_ref[i]);
            sq_diff += d * d;
            sq_ref  += static_cast<double>(g_ref[i]) * static_cast<double>(g_ref[i]);
            max_abs  = std::max(max_abs, std::fabs(d));
        }
        double rel_l2 = std::sqrt(sq_diff) / std::max(std::sqrt(sq_ref), 1e-12);

        const PpoMetricsBuf* mr = met_ref.ptr<PpoMetricsBuf>();
        const PpoMetricsBuf* mf = met_fl.ptr<PpoMetricsBuf>();
        double met_diff = std::max({
            std::fabs(static_cast<double>(mf->pg_loss   - mr->pg_loss)),
            std::fabs(static_cast<double>(mf->vf_loss   - mr->vf_loss)),
            std::fabs(static_cast<double>(mf->ent_loss  - mr->ent_loss)),
            std::fabs(static_cast<double>(mf->approx_kl - mr->approx_kl)),
            std::fabs(static_cast<double>(mf->clipfrac  - mr->clipfrac)),
            std::fabs(static_cast<double>(mf->adv_mean  - mr->adv_mean)),
            std::fabs(static_cast<double>(mf->adv_inv_std - mr->adv_inv_std))
        });

        bool ok = (rel_l2 < 3e-3) && (max_abs < 3e-3) && (met_diff < 3e-3);
        all_ok &= ok;
        std::printf("  FLASHPPO SRAM PARITY [H=%u %s N=%u %s%s]: grad_relL2=%.3e | max_abs=%.3e | met_diff=%.3e | %s\n",
                    HID, as.describe().c_str(), N_mb, c.label, c.specialized ? " spec" : "", rel_l2, max_abs, met_diff,
                    ok ? "PASS" : "FAIL");

        // The minibatch split between FlashPPO and CpuPpo, whose row flash_ppo_reduce adds: all of it on the CPU,
        // then a tile-aligned split like the trainer's, about 60% on the GPU. Each must match the reference as
        // FlashPPO alone does. The adv stats are the ones the FlashPPO run above left in met_fl.
        auto cpu_job = [&](uint32_t N_gpu, float* row) {
            CpuPpoJob job;
            job.obs          = obs16.ptr<uint16_t>();
            job.actions      = actions.raw_ptr;
            job.old_logprobs = old_lp.host_ptr;
            job.old_values   = old_val.host_ptr;
            job.advantages   = adv.host_ptr;
            job.returns      = ret.host_ptr;
            job.masks        = masks.u8_ptr();
            job.perm         = perm.u32_ptr();
            job.weights      = reinterpret_cast<const float*>([net_fl.weights_arena.buf contents]);
            job.rms_mean     = net_fl.rms_mean.host_ptr;
            job.rms_inv_std  = net_fl.rms_inv_std.host_ptr;
            job.metrics      = met_fl.ptr<PpoMetricsBuf>();
            job.fp           = fp;
            job.pp           = pp;
            job.hidden       = HID;
            job.n_begin      = N_gpu;
            job.n_end        = N_mb;
            job.partial      = row;
            return job;
        };
        auto encode_flash_part = [&](id<MTLComputeCommandEncoder> enc, uint32_t N_gpu) {
            PpoLossParams pp_gpu = pp;
            pp_gpu.N = N_gpu;
            [enc setBuffer:obs16.buf                    offset:obs16.offset_bytes                    atIndex:0];
            [enc setBuffer:actions.buf                  offset:actions.offset_bytes                  atIndex:1];
            [enc setBuffer:old_lp.buf                   offset:old_lp.offset_bytes                   atIndex:2];
            [enc setBuffer:old_val.buf                  offset:old_val.offset_bytes                  atIndex:3];
            [enc setBuffer:adv.buf                      offset:adv.offset_bytes                      atIndex:4];
            [enc setBuffer:ret.buf                      offset:ret.offset_bytes                      atIndex:5];
            [enc setBuffer:masks.buf                    offset:masks.offset_bytes                    atIndex:6];
            [enc setBuffer:perm.buf                     offset:perm.offset_bytes                     atIndex:7];
            [enc setBuffer:net_fl.weights_f16_arena.buf offset:0                                     atIndex:8];
            [enc setBuffer:net_fl.weights_arena.buf     offset:0                                     atIndex:9];
            [enc setBuffer:net_fl.rms_mean.buf          offset:net_fl.rms_mean.offset_bytes          atIndex:10];
            [enc setBuffer:net_fl.rms_inv_std.buf       offset:net_fl.rms_inv_std.offset_bytes       atIndex:11];
            [enc setBuffer:met_fl.buf                   offset:met_fl.offset_bytes                   atIndex:12];
            [enc setBuffer:net_fl.t_dw_partials.buf     offset:net_fl.t_dw_partials.offset_bytes     atIndex:13];
            [enc setBytes:&fp length:sizeof(fp) atIndex:14];
            [enc setBytes:&pp_gpu length:sizeof(pp_gpu) atIndex:15];
            dispatch_groups(enc, c.specialized ? pso_spec : ctx.pso(net_fl.flash_ppo_kernel()), num_slices,
                            net_fl.flash_ppo_threads());
        };
        auto encode_reduce_with_cpu = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> row_buf, size_t row_off) {
            FlashPpoParams fp_split = fp;
            fp_split.cpu_slices = 1u;
            [enc setBuffer:net_fl.t_dw_partials.buf offset:net_fl.t_dw_partials.offset_bytes atIndex:0];
            [enc setBuffer:net_fl.grads_arena.buf   offset:0                                  atIndex:1];
            [enc setBuffer:met_fl.buf               offset:met_fl.offset_bytes               atIndex:2];
            [enc setBytes:&fp_split length:sizeof(fp_split) atIndex:3];
            [enc setBytes:&pp length:sizeof(pp) atIndex:4];
            [enc setBuffer:row_buf                  offset:row_off                           atIndex:5];
            dispatch_1d(enc, ctx.pso("flash_ppo_reduce"), padded_params + 1u, 256u);
        };
        auto check_split = [&](const char* how, uint32_t N_gpu) {
            double sq_d = 0.0, max_d = 0.0;
            for (uint32_t i = 0; i < padded_params; ++i) {
                double d = static_cast<double>(g_fl[i]) - static_cast<double>(g_ref[i]);
                sq_d  += d * d;
                max_d  = std::max(max_d, std::fabs(d));
            }
            const double rel_s = std::sqrt(sq_d) / std::max(std::sqrt(sq_ref), 1e-12);
            const double met_s = std::max({
                std::fabs(static_cast<double>(mf->pg_loss   - mr->pg_loss)),
                std::fabs(static_cast<double>(mf->vf_loss   - mr->vf_loss)),
                std::fabs(static_cast<double>(mf->ent_loss  - mr->ent_loss)),
                std::fabs(static_cast<double>(mf->approx_kl - mr->approx_kl)),
                std::fabs(static_cast<double>(mf->clipfrac  - mr->clipfrac))
            });
            const bool ok_s = (rel_s < 3e-3) && (max_d < 3e-3) && (met_s < 3e-3);
            all_ok &= ok_s;
            std::printf("  FLASHPPO+CPU %s [H=%u %s N=%u %s%s, CPU %u-%u]: grad_relL2=%.3e | max_abs=%.3e | met_diff=%.3e | %s\n",
                        how, HID, as.describe().c_str(), N_mb, c.label, c.specialized ? " spec" : "", N_gpu, N_mb, rel_s,
                        max_d, met_s, ok_s ? "PASS" : "FAIL");
        };
        const uint32_t split_gpu = std::min(N_mb, ((N_mb * 3u / 5u) / 32u) * 32u);
        for (const uint32_t N_gpu : {0u, split_gpu}) {
            cpu.run(cpu_job(N_gpu, cpu_row.host_ptr));
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                encode_flash_part(enc, N_gpu);
                encode_reduce_with_cpu(enc, cpu_row.buf, cpu_row.offset_bytes);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            }
            check_split("PARITY", N_gpu);
        }

        // The same split through CpuPpoShare, as the trainer runs it: a buffer that ends with the ready signal, the
        // GPU's part in its own buffer, and the reduce in a buffer the share commits once the CPU's row is written.
        // The first buffer is held until the reduce has been handed over, so a reduce committed without waiting for
        // the CPU would run before the CPU even sees the ready signal. The job's permutation is a scratch copy, zeroed
        // once submitted: the share must keep its own copy (a deferred job outlives the trainer's buffer).
        {
            std::memset([net_fl.grads_arena.buf contents], 0, static_cast<size_t>(padded_params) * sizeof(float));
            CpuPpoShare share(ctx.device, padded_params + 8u, 2u, 0.4f);
            CpuPpoJob job = cpu_job(split_gpu, share.row());
            std::vector<uint32_t> scratch_perm(job.perm, job.perm + fp.mb_offset + fp.MB);
            job.perm = scratch_perm.data();
            const uint64_t v = share.submit(job, CpuShareKind::Sync, scratch_perm.data() + fp.mb_offset, fp.MB);
            std::fill(scratch_perm.begin(), scratch_perm.end(), 0u);
            @autoreleasepool {
                id<MTLSharedEvent> gate = [ctx.device newSharedEvent];
                id<MTLCommandBuffer> inputs = [ctx.queue commandBuffer];
                [inputs encodeWaitForEvent:gate value:1u];
                id<MTLBlitCommandEncoder> blit = [inputs blitCommandEncoder];  // GPU work after the gate, so the
                [blit fillBuffer:net_fl.t_dw_partials.buf                       // buffers behind follow without a gap
                           range:NSMakeRange(net_fl.t_dw_partials.offset_bytes, 4096u) value:0u];
                [blit endEncoding];
                [inputs encodeSignalEvent:share.ready_event() value:v];
                [inputs commit];
                id<MTLCommandBuffer> gpu_part = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [gpu_part computeCommandEncoder];
                encode_flash_part(enc, split_gpu);
                [enc endEncoding];
                share.set_gpu_part(v, gpu_part, split_gpu);
                [gpu_part commit];
                id<MTLCommandBuffer> reduce = [ctx.queue commandBuffer];
                [reduce enqueue];
                enc = [reduce computeCommandEncoder];
                encode_reduce_with_cpu(enc, share.row_buffer(), 0u);
                [enc endEncoding];
                share.commit_after(v, reduce);
                gate.signaledValue = 1u;
                share.wait_committed(v);
                [reduce waitUntilCompleted];
            }
            check_split("SHARE", split_gpu);
        }
    }
    return all_ok;
}

static bool verify_rnd_curiosity(const MetalCtx& ctx) {
    // Verify GPU RND: (1) predictor MSE drops >95% on seen distribution,
    // (2) unseen OOD states maintain >5x higher intrinsic curiosity bonus,
    // (3) reward buffer receives strictly positive finite intrinsic bonuses.
    const uint32_t N = 256u, obs_dim = 16u;
    RndModule rnd;
    rnd.init(ctx, obs_dim, N, 2026ULL, false); // shared arenas so we can read raw_err directly!

    Arena aux;
    Tensor obs_seen, obs_novel, rew, dummy_rms;
    aux.reg(obs_seen,  {N, obs_dim});
    aux.reg(obs_novel, {N, obs_dim});
    aux.reg(rew,       {N});
    aux.reg(dummy_rms, {obs_dim});
    aux.finalize(ctx.device, "rnd_verify");

    Pcg32 rng;
    pcg32_seed(&rng, 424242ULL, 99ULL);
    for (uint32_t i = 0; i < N * obs_dim; ++i) {
        obs_seen.host_ptr[i]  = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.6f;
        obs_novel.host_ptr[i] = 2.0f + (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.6f;
    }
    for (uint32_t d = 0; d < obs_dim; ++d) dummy_rms.host_ptr[d] = 1.0f;

    auto eval_mean_err = [&](const Tensor& obs_t, bool do_upd, bool add_rew) -> double {
        if (add_rew) std::memset(rew.host_ptr, 0, rew.byte_size());
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            rnd.encode_step_and_update(enc, obs_t.buf, obs_t.offset_bytes, false, false,
                                       dummy_rms.buf, dummy_rms.offset_bytes,
                                       dummy_rms.buf, dummy_rms.offset_bytes,
                                       rew.buf, rew.offset_bytes, N, 0.25f, 1e-2f, add_rew, do_upd);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        double s = 0.0;
        for (uint32_t i = 0; i < N; ++i) s += static_cast<double>(rnd.a_raw_err.host_ptr[i]);
        return s / static_cast<double>(N);
    };

    double init_seen = eval_mean_err(obs_seen, false, false);
    for (int step = 0; step < 400; ++step) {
        (void)eval_mean_err(obs_seen, true, step == 0);
    }
    double final_seen = eval_mean_err(obs_seen, false, false);
    double novel_err  = eval_mean_err(obs_novel, false, true);
    double mean_bonus = 0.0;
    for (uint32_t i = 0; i < N; ++i) mean_bonus += static_cast<double>(rew.host_ptr[i]);
    mean_bonus /= static_cast<double>(N);

    double drop_ratio  = final_seen / std::max(init_seen, 1e-12);
    double novel_ratio = novel_err  / std::max(final_seen, 1e-12);
    bool ok = std::isfinite(final_seen) && std::isfinite(novel_err) && std::isfinite(mean_bonus) &&
              (drop_ratio < 0.05) && (novel_ratio > 10.0) && (mean_bonus > 0.01);
    std::printf("  GPU RND CURIOSITY: init_mse=%.4f -> seen_mse=%.5f (%.1f%% drop) | novel_mse=%.4f (%.1fx ratio) | bonus=%.3f | %s\n",
                init_seen, final_seen, (1.0 - drop_ratio) * 100.0, novel_err, novel_ratio, mean_bonus, ok ? "PASS" : "FAIL");
    return ok;
}

static bool verify_td3_gradcheck(const MetalCtx& ctx) {
    // Verify BOTH FastTD3 Critic Bellman MSE gradients (Q1 & Q2) AND Actor deterministic policy
    // gradient d(-Q1(s, tanh(pi(s)))) / d(theta_actor) directly against CPU fp64 finite differences!
    const uint32_t N = 16u, obs_dim = 6u, act_dim = 2u, H = 8u;
    FastTd3Net net;
    net.init(ctx, obs_dim, act_dim, H, N, N, 9999ULL, false); // shared arenas for gradcheck!

    Arena aux;
    Tensor obs_f32, obs_f16, nobs_f32, nobs_f16, sa_f32, sa_f16, rew, done;
    aux.reg(obs_f32,  {N, net.obs_dim_pad});
    aux.reg(obs_f16,  {N, net.obs_dim_pad}, sizeof(uint16_t));
    aux.reg(nobs_f32, {N, net.obs_dim_pad});
    aux.reg(nobs_f16, {N, net.obs_dim_pad}, sizeof(uint16_t));
    aux.reg(sa_f32,   {N, net.sa_pad});
    aux.reg(sa_f16,   {N, net.sa_pad},      sizeof(uint16_t));
    aux.reg(rew,      {N});
    aux.reg(done,     {N});
    aux.finalize(ctx.device, "td3_gradcheck");

    Pcg32 rng;
    pcg32_seed(&rng, 314159ULL, 271828ULL);
    auto rf = [&]() { return (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.6f; };
    std::memset(obs_f32.host_ptr,  0, obs_f32.byte_size());
    std::memset(nobs_f32.host_ptr, 0, nobs_f32.byte_size());
    std::memset(sa_f32.host_ptr,   0, sa_f32.byte_size());
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t d = 0; d < obs_dim; ++d) {
            float o = rf(), no = rf();
            obs_f32.host_ptr[i * net.obs_dim_pad + d]  = o;
            nobs_f32.host_ptr[i * net.obs_dim_pad + d] = no;
            sa_f32.host_ptr[i * net.sa_pad + d]        = o;
        }
        for (uint32_t d = 0; d < act_dim; ++d) sa_f32.host_ptr[i * net.sa_pad + obs_dim + d] = std::tanh(rf());
        rew.host_ptr[i]  = rf();
        done.host_ptr[i] = (i % 5u == 0u) ? 1.0f : 0.0f;
    }

    Td3Params tp{};
    tp.N            = N;
    tp.B            = N;
    tp.obs_dim      = obs_dim;
    tp.obs_dim_pad  = net.obs_dim_pad;
    tp.act_dim      = act_dim;
    tp.sa_pad       = net.sa_pad;
    tp.gamma        = 0.99f;
    tp.policy_noise = 0.0f; // deterministic target smoothing for exact fp64 FD comparison!
    tp.noise_clip   = 0.5f;
    tp.inv_batch    = 1.0f / static_cast<float>(N);
    tp.seed_step    = 1u;
    tp.pre_act_reg  = 0.01f;

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        auto cast = [&](const Tensor& s, const Tensor& d) {
            uint32_t c = static_cast<uint32_t>(s.numel);
            [enc setBuffer:s.buf offset:s.offset_bytes atIndex:0];
            [enc setBuffer:d.buf offset:d.offset_bytes atIndex:1];
            [enc setBytes:&c length:sizeof(c) atIndex:2];
            dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), c);
        };
        cast(obs_f32, obs_f16); cast(nobs_f32, nobs_f16); cast(sa_f32, sa_f16);
        net.encode_critic_grads(enc, nobs_f16.buf, nobs_f16.offset_bytes,
                                sa_f16.buf, sa_f16.offset_bytes,
                                rew.buf, rew.offset_bytes, done.buf, done.offset_bytes, tp);
        net.encode_actor_grads(enc, obs_f16.buf, obs_f16.offset_bytes, tp);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    // CPU fp64 reference evaluators for Critic Loss & Actor Loss
    auto mlp2_eval = [&](const double* x, uint32_t in_d, uint32_t out_d, uint32_t stride_in,
                         const std::vector<double>& W1, const std::vector<double>& b1,
                         const std::vector<double>& W2, const std::vector<double>& b2,
                         const std::vector<double>& W3, const std::vector<double>& b3,
                         std::vector<double>& out) {
        std::vector<double> h1(H), h2(H);
        out.resize(out_d);
        for (uint32_t h = 0; h < H; ++h) {
            double a = b1[h];
            for (uint32_t c = 0; c < in_d; ++c) a += x[c] * W1[h * stride_in + c];
            h1[h] = a * sigmoid_d(a);
        }
        for (uint32_t h = 0; h < H; ++h) {
            double a = b2[h];
            for (uint32_t c = 0; c < H; ++c) a += h1[c] * W2[h * H + c];
            h2[h] = a * sigmoid_d(a);
        }
        for (uint32_t o = 0; o < out_d; ++o) {
            double a = b3[o];
            for (uint32_t c = 0; c < H; ++c) a += h2[c] * W3[o * H + c];
            out[o] = a;
        }
    };

    auto cp = [](const Tensor& t) {
        std::vector<double> v(t.numel);
        for (size_t i = 0; i < t.numel; ++i) v[i] = static_cast<double>(t.host_ptr[i]);
        return v;
    };
    std::vector<double> Wa1 = cp(net.Wa1), ba1 = cp(net.ba1), Wa2 = cp(net.Wa2), ba2 = cp(net.ba2), Wa3 = cp(net.Wa3), ba3 = cp(net.ba3);
    std::vector<double> Wq11 = cp(net.Wq1_1), bq11 = cp(net.bq1_1), Wq12 = cp(net.Wq1_2), bq12 = cp(net.bq1_2), Wq13 = cp(net.Wq1_3), bq13 = cp(net.bq1_3);
    std::vector<double> Wq21 = cp(net.Wq2_1), bq21 = cp(net.bq2_1), Wq22 = cp(net.Wq2_2), bq22 = cp(net.bq2_2), Wq23 = cp(net.Wq2_3), bq23 = cp(net.bq2_3);

    // Precompute exact Bellman targets y_i (target weights == initial online weights)
    std::vector<double> y_targ(N);
    for (uint32_t i = 0; i < N; ++i) {
        std::vector<double> no(obs_dim), a_out, nsa(net.sa_pad, 0.0), tq1, tq2;
        for (uint32_t d = 0; d < obs_dim; ++d) {
            no[d]  = static_cast<double>(nobs_f32.host_ptr[i * net.obs_dim_pad + d]);
            nsa[d] = no[d];
        }
        mlp2_eval(no.data(), obs_dim, act_dim, net.obs_dim_pad, Wa1, ba1, Wa2, ba2, Wa3, ba3, a_out);
        for (uint32_t d = 0; d < act_dim; ++d) nsa[obs_dim + d] = std::tanh(a_out[d]);
        mlp2_eval(nsa.data(), obs_dim + act_dim, 1u, net.sa_pad, Wq11, bq11, Wq12, bq12, Wq13, bq13, tq1);
        mlp2_eval(nsa.data(), obs_dim + act_dim, 1u, net.sa_pad, Wq21, bq21, Wq22, bq22, Wq23, bq23, tq2);
        y_targ[i] = static_cast<double>(rew.host_ptr[i]) + 0.99 * (1.0 - static_cast<double>(done.host_ptr[i])) * std::min(tq1[0], tq2[0]);
    }

    auto eval_critic_loss = [&]() {
        double loss = 0.0;
        std::vector<double> sa(obs_dim + act_dim), q1, q2;
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t d = 0; d < obs_dim + act_dim; ++d) sa[d] = static_cast<double>(sa_f32.host_ptr[i * net.sa_pad + d]);
            mlp2_eval(sa.data(), obs_dim + act_dim, 1u, net.sa_pad, Wq11, bq11, Wq12, bq12, Wq13, bq13, q1);
            mlp2_eval(sa.data(), obs_dim + act_dim, 1u, net.sa_pad, Wq21, bq21, Wq22, bq22, Wq23, bq23, q2);
            double e1 = q1[0] - y_targ[i], e2 = q2[0] - y_targ[i];
            loss += 0.5 * (e1 * e1 + e2 * e2);
        }
        return loss / static_cast<double>(N);
    };

    auto eval_actor_loss = [&]() {
        double loss = 0.0;
        std::vector<double> o(obs_dim), a_out, sa(obs_dim + act_dim), q1;
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t d = 0; d < obs_dim; ++d) {
                o[d]  = static_cast<double>(obs_f32.host_ptr[i * net.obs_dim_pad + d]);
                sa[d] = o[d];
            }
            mlp2_eval(o.data(), obs_dim, act_dim, net.obs_dim_pad, Wa1, ba1, Wa2, ba2, Wa3, ba3, a_out);
            for (uint32_t d = 0; d < act_dim; ++d) {
                sa[obs_dim + d] = std::tanh(a_out[d]);
                loss += 0.5 * static_cast<double>(tp.pre_act_reg) * a_out[d] * a_out[d];
            }
            mlp2_eval(sa.data(), obs_dim + act_dim, 1u, net.sa_pad, Wq11, bq11, Wq12, bq12, Wq13, bq13, q1);
            loss -= q1[0];
        }
        return loss / static_cast<double>(N);
    };

    auto check_fd = [&](const float* gpu_g, std::vector<double>& param, auto eval_fn) -> double {
        const double eps = 1e-4;
        double sq_d = 0.0, sq_r = 0.0;
        for (size_t i = 0; i < param.size(); ++i) {
            double orig = param[i];
            param[i] = orig + eps; double lp = eval_fn();
            param[i] = orig - eps; double lm = eval_fn();
            param[i] = orig;
            double num = (lp - lm) / (2.0 * eps);
            double d   = static_cast<double>(gpu_g[i]) - num;
            sq_d += d * d; sq_r += num * num;
        }
        return std::sqrt(sq_d) / std::max(std::sqrt(sq_r), 1e-12);
    };

    double e_q1 = std::max({check_fd(net.dWq1_1.host_ptr, Wq11, eval_critic_loss),
                            check_fd(net.dWq1_2.host_ptr, Wq12, eval_critic_loss),
                            check_fd(net.dWq1_3.host_ptr, Wq13, eval_critic_loss)});
    double e_q2 = std::max({check_fd(net.dWq2_1.host_ptr, Wq21, eval_critic_loss),
                            check_fd(net.dWq2_2.host_ptr, Wq22, eval_critic_loss),
                            check_fd(net.dWq2_3.host_ptr, Wq23, eval_critic_loss)});
    double e_pi = std::max({check_fd(net.dWa1.host_ptr, Wa1, eval_actor_loss),
                            check_fd(net.dWa2.host_ptr, Wa2, eval_actor_loss),
                            check_fd(net.dWa3.host_ptr, Wa3, eval_actor_loss)});

    bool ok = (e_q1 < 5e-3) && (e_q2 < 5e-3) && (e_pi < 5e-3);
    std::printf("  FASTTD3 FP64 GRADCHECK [FP16]: Q1_relL2=%.3e | Q2_relL2=%.3e | Actor(-Q1)_relL2=%.3e | %s\n",
                e_q1, e_q2, e_pi, ok ? "PASS" : "FAIL");
    return ok;
}

static bool verify_entity_invariance(const MetalCtx& ctx) {
    // Verify 100% permutation invariance over entity slots AND exact zero leakage from masked slots (FP32 & FP16, Cross-Attn & Self-Attn)
    const uint32_t ego = 8u, K = 8u, ed = 8u, obs_dim = ego + K * ed;
    const ActionSpec as = ActionSpec::discrete(5u);
    const uint32_t N = 4u; // 0=orig, 1=shuffled slots, 2=corrupted inactive slots, 3=all inactive
    bool all_ok = true;

    for (int mode = 0; mode < 4; ++mode) {
        const bool use_fp16 = (mode & 1) != 0;
        const bool use_sa   = (mode & 2) != 0;
        const EntitySpec es = EntitySpec::make(obs_dim, ego, K, ed, 64u, 4u, use_sa);
        PufferNet net;
        net.init(ctx, obs_dim, 64u, 1u, as, 0u, 1u, N, 9001ULL + mode, use_fp16, false, ConvSpec{}, false, 0u, ARCH_MLP, false, es);
        Arena aux;
        Tensor obs_f32, dones;
        aux.reg(obs_f32, {N, net.obs_dim_pad});
        aux.reg(dones, {N});
        aux.finalize(ctx.device, "ent_inv_aux");
        std::memset(dones.host_ptr, 0, dones.byte_size());

        Pcg32 rng;
        pcg32_seed(&rng, 12345ULL, 6789ULL);
        auto rf = [&]() { return (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.8f; };
        std::vector<float> base(obs_dim, 0.0f);
        for (uint32_t d = 0; d < ego; ++d) base[d] = rf();
        // Activate 5 of 8 entity slots (0, 2, 3, 5, 7)
        const uint8_t active_flags[8] = {1, 0, 1, 1, 0, 1, 0, 1};
        for (uint32_t e = 0; e < K; ++e) {
            for (uint32_t d = 0; d < ed - 1u; ++d) base[ego + e * ed + d] = rf();
            base[ego + e * ed + ed - 1u] = active_flags[e] ? 1.0f : 0.0f;
        }

        // Row 0: original
        std::memcpy(obs_f32.host_ptr + 0 * net.obs_dim_pad, base.data(), obs_dim * sizeof(float));
        // Row 1: reversed/permuted slot order
        const uint32_t perm[8] = {7, 4, 2, 6, 0, 5, 1, 3};
        std::memcpy(obs_f32.host_ptr + 1 * net.obs_dim_pad, base.data(), ego * sizeof(float));
        for (uint32_t e = 0; e < K; ++e) {
            std::memcpy(obs_f32.host_ptr + 1 * net.obs_dim_pad + ego + e * ed,
                        base.data() + ego + perm[e] * ed, ed * sizeof(float));
        }
        // Row 2: identical active slots, huge garbage injected into inactive slots (active flag stays 0)
        std::memcpy(obs_f32.host_ptr + 2 * net.obs_dim_pad, base.data(), obs_dim * sizeof(float));
        for (uint32_t e = 0; e < K; ++e) {
            if (!active_flags[e]) {
                for (uint32_t d = 0; d < ed - 1u; ++d)
                    obs_f32.host_ptr[2 * net.obs_dim_pad + ego + e * ed + d] = 999.0f * (d + 1u);
            }
        }
        // Row 3: all 8 slots inactive (active=0) -> finite output check
        std::memcpy(obs_f32.host_ptr + 3 * net.obs_dim_pad, base.data(), ego * sizeof(float));
        for (uint32_t e = 0; e < K; ++e) {
            for (uint32_t d = 0; d < ed; ++d) obs_f32.host_ptr[3 * net.obs_dim_pad + ego + e * ed + d] = 0.0f;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            if (use_fp16) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                uint32_t cnt = static_cast<uint32_t>(obs_f32.numel);
                [enc setBuffer:obs_f32.buf   offset:obs_f32.offset_bytes   atIndex:0];
                [enc setBuffer:net.t_obs.buf offset:net.t_obs.offset_bytes atIndex:1];
                [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
                dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), cnt);
                [enc endEncoding];
            } else {
                std::memcpy(net.t_obs.host_ptr, obs_f32.host_ptr, obs_f32.byte_size());
            }
            net.encode_train_forward(cmd, dones);
            [cmd commit];
            [cmd waitUntilCompleted];
        }

        double max_perm_diff = 0.0, max_mask_diff = 0.0;
        bool finite_empty = std::isfinite(net.t_values.host_ptr[3]);
        for (uint32_t o = 0; o < 5u; ++o) {
            max_perm_diff = std::max(max_perm_diff, std::fabs(static_cast<double>(net.t_logits.host_ptr[0 * 5u + o] - net.t_logits.host_ptr[1 * 5u + o])));
            max_mask_diff = std::max(max_mask_diff, std::fabs(static_cast<double>(net.t_logits.host_ptr[0 * 5u + o] - net.t_logits.host_ptr[2 * 5u + o])));
            if (!std::isfinite(net.t_logits.host_ptr[3 * 5u + o])) finite_empty = false;
        }
        max_perm_diff = std::max(max_perm_diff, std::fabs(static_cast<double>(net.t_values.host_ptr[0] - net.t_values.host_ptr[1])));
        max_mask_diff = std::max(max_mask_diff, std::fabs(static_cast<double>(net.t_values.host_ptr[0] - net.t_values.host_ptr[2])));

        double thresh = use_fp16 ? 5e-3 : 1e-5;
        bool ok = (max_perm_diff < thresh) && (max_mask_diff == 0.0) && finite_empty;
        all_ok &= ok;
        std::printf("  ENTITY INVARIANCE [%s%s]: perm_diff=%.3e | masked_leak=%.3e | zero_ent=%s | %s\n",
                    use_fp16 ? "FP16" : "FP32", use_sa ? "+SA" : "", max_perm_diff, max_mask_diff,
                    finite_empty ? "FINITE" : "NAN", ok ? "PASS" : "FAIL");
    }
    return all_ok;
}

} // namespace

// ============================================================================
// Gate 2: 24-Way Numerical Gradient Verification (FP32 & FP16)
// Covers: Discrete, MultiDiscrete, Continuous, ContinuousTanh, Action Masking,
//         Symlog, MPS-GEMM Conv2D, Entity Cross-Attention, CTDE Critic, KL-PPO,
//         Behavior Cloning, ARCH_MLP + Fused sgm_64x64_bias_silu_f16
// ============================================================================
int run_grad_tests(const MetalCtx& ctx) {
    const uint32_t md_b3[3] = {5u, 2u, 3u};
    const uint32_t md_b2[2] = {5u, 2u};
    const ConvSpec no_conv{};
    const ConvSpec tiny_conv = ConvSpec::make(36u, 2u, 4u, 4u, 4u, 4u);
    const EntitySpec tiny_ent = EntitySpec::make(20u, 4u, 4u, 4u, 8u, 2u, false);
    const EntitySpec tiny_sa  = EntitySpec::make(20u, 4u, 4u, 4u, 8u, 2u, true);

    const bool additional[] = {
        verify_sgm_multitile(ctx),
        verify_sgm_bwd_multitile(ctx),
        verify_fused_mlp_rollout(ctx),
        verify_flash_ppo_gradcheck(ctx),
        verify_rnd_curiosity(ctx),
        verify_td3_gradcheck(ctx),
        verify_entity_invariance(ctx),
    };
    const bool gradients[] = {
        run_single_gradcheck(ctx, "discrete(4)",               ActionSpec::discrete(4u),           no_conv,   false, false,  0u, 0.0f,  false, false, 1e-3),
        run_single_gradcheck(ctx, "discrete(4)",               ActionSpec::discrete(4u),           no_conv,   false, false,  0u, 0.0f,  false, true,  5e-3),
        run_single_gradcheck(ctx, "multidiscrete(5,2,3)",      ActionSpec::multi_discrete(md_b3,3),no_conv,   false, false,  0u, 0.0f,  false, false, 1e-3),
        run_single_gradcheck(ctx, "multidiscrete(5,2,3)",      ActionSpec::multi_discrete(md_b3,3),no_conv,   false, false,  0u, 0.0f,  false, true,  5e-3),
        run_single_gradcheck(ctx, "continuous(3)+log_std",     ActionSpec::continuous(3u),         no_conv,   false, false,  0u, 0.0f,  false, false, 1e-3),
        run_single_gradcheck(ctx, "continuous(3)+log_std",     ActionSpec::continuous(3u),         no_conv,   false, false,  0u, 0.0f,  false, true,  5e-3),
        run_single_gradcheck(ctx, "continuous_tanh(3)+jac",    ActionSpec::continuous_tanh(3u),    no_conv,   false, false,  0u, 0.0f,  false, false, 1e-3),
        run_single_gradcheck(ctx, "continuous_tanh(3)+jac",    ActionSpec::continuous_tanh(3u),    no_conv,   false, false,  0u, 0.0f,  false, true,  5e-3),
        run_single_gradcheck(ctx, "mask+symlog+MD(5,2)",       ActionSpec::multi_discrete(md_b2,2),no_conv,   true,  true,   0u, 0.0f,  false, false, 1e-3),
        run_single_gradcheck(ctx, "mask+symlog+MD(5,2)",       ActionSpec::multi_discrete(md_b2,2),no_conv,   true,  true,   0u, 0.0f,  false, true,  5e-3),
        run_single_gradcheck(ctx, "conv2d(2x4x4+4)+symlog",    ActionSpec::discrete(4u),           tiny_conv, false, true,   0u, 0.0f,  false, false, 1e-3),
        run_single_gradcheck(ctx, "conv2d(2x4x4+4)+symlog",    ActionSpec::discrete(4u),           tiny_conv, false, true,   0u, 0.0f,  false, true,  5e-3),
        run_single_gradcheck(ctx, "ctde_critic(8/12)+symlog",  ActionSpec::multi_discrete(md_b2,2),no_conv,   true,  true,  12u, 0.0f,  false, false, 1e-3),
        run_single_gradcheck(ctx, "ctde_critic(8/12)+symlog",  ActionSpec::multi_discrete(md_b2,2),no_conv,   true,  true,  12u, 0.0f,  false, true,  5e-3),
        run_single_gradcheck(ctx, "kl_ppo+mask+MD(5,2)",       ActionSpec::multi_discrete(md_b2,2),no_conv,   true,  false,  0u, 0.15f, false, false, 1e-3),
        run_single_gradcheck(ctx, "kl_ppo+mask+MD(5,2)",       ActionSpec::multi_discrete(md_b2,2),no_conv,   true,  false,  0u, 0.15f, false, true,  5e-3),
        run_single_gradcheck(ctx, "kl_ppo+cont_tanh(3)",       ActionSpec::continuous_tanh(3u),    no_conv,   false, true,   0u, 0.15f, false, false, 1e-3),
        run_single_gradcheck(ctx, "kl_ppo+cont_tanh(3)",       ActionSpec::continuous_tanh(3u),    no_conv,   false, true,   0u, 0.15f, false, true,  5e-3),
        run_single_gradcheck(ctx, "bc_loss+mask+MD(5,2)",      ActionSpec::multi_discrete(md_b2,2),no_conv,   true,  false,  0u, 0.0f,  true,  false, 1e-3),
        run_single_gradcheck(ctx, "bc_loss+cont_tanh(3)",      ActionSpec::continuous_tanh(3u),    no_conv,   false, false,  0u, 0.0f,  true,  true,  5e-3),
        run_single_gradcheck(ctx, "mlp(L=2,H=16)+symlog",      ActionSpec::discrete(4u),           no_conv,   false, true,   0u, 0.0f,  false, false, 1e-3, ARCH_MLP),
        run_single_gradcheck(ctx, "mlp(L=2,H=16)+symlog+sgm",  ActionSpec::discrete(4u),           no_conv,   false, true,   0u, 0.0f,  false, true,  5e-3, ARCH_MLP),
        run_single_gradcheck(ctx, "mlp_loop(L=1,R=3)+symlog",  ActionSpec::discrete(4u),           no_conv,   false, true,   0u, 0.0f,  false, false, 1e-3, ARCH_MLP, EntitySpec{}, GradNet::Small, 3u),
        run_single_gradcheck(ctx, "mlp_loop(L=1,R=3,H=64)+sgm",ActionSpec::discrete(4u),           no_conv,   false, true,   0u, 0.0f,  false, true,  5e-3, ARCH_MLP, EntitySpec{}, GradNet::Small, 3u),
        run_single_gradcheck(ctx, "entity_attn(4,4x4,d8,h2)",  ActionSpec::multi_discrete(md_b2,2),no_conv,   false, true,   0u, 0.0f,  false, false, 1e-3, ARCH_MLP, tiny_ent),
        run_single_gradcheck(ctx, "entity_attn(4,4x4,d8,h2)",  ActionSpec::multi_discrete(md_b2,2),no_conv,   false, true,   0u, 0.0f,  false, true,  5e-3, ARCH_MLP, tiny_ent),
        run_single_gradcheck(ctx, "entity_self_attn(4,4x4,h2)",ActionSpec::multi_discrete(md_b2,2),no_conv,   false, true,   0u, 0.0f,  false, false, 1e-3, ARCH_MLP, tiny_sa),
        run_single_gradcheck(ctx, "entity_self_attn(4,4x4,h2)",ActionSpec::multi_discrete(md_b2,2),no_conv,   false, true,   0u, 0.0f,  false, true,  5e-3, ARCH_MLP, tiny_sa),
        run_single_gradcheck(ctx, "entity_attn+mingru",        ActionSpec::multi_discrete(md_b2,2),no_conv,   false, true,   0u, 0.0f,  false, false, 1e-3, ARCH_MINGRU, tiny_ent),
        run_single_gradcheck(ctx, "entity_attn+mingru",        ActionSpec::multi_discrete(md_b2,2),no_conv,   false, true,   0u, 0.0f,  false, true,  5e-3, ARCH_MINGRU, tiny_ent),
        run_single_gradcheck(ctx, "entity_self_attn+mingru",   ActionSpec::multi_discrete(md_b2,2),no_conv,   false, true,   0u, 0.0f,  false, false, 1e-3, ARCH_MINGRU, tiny_sa),
        run_single_gradcheck(ctx, "entity_self_attn+mingru",   ActionSpec::multi_discrete(md_b2,2),no_conv,   false, true,   0u, 0.0f,  false, true,  5e-3, ARCH_MINGRU, tiny_sa),
        run_single_gradcheck(ctx, "matched(L=3,H=32)",         ActionSpec::discrete(4u),           no_conv,   false, false,  0u, 0.0f,  false, true,  5e-3, ARCH_MINGRU, EntitySpec{}, GradNet::Matched),
        run_single_gradcheck(ctx, "matched(L=3,H=32)+fused",   ActionSpec::discrete(4u),           no_conv,   false, false,  0u, 0.0f,  false, true,  5e-3, ARCH_MINGRU, EntitySpec{}, GradNet::MatchedFused),
        run_single_gradcheck(ctx, "matched(L=3,H=32)+fastscan",ActionSpec::discrete(4u),           no_conv,   false, false,  0u, 0.0f,  false, true,  5e-3, ARCH_MINGRU, EntitySpec{}, GradNet::MatchedFastScan),
    };
    const size_t cases = sizeof(gradients) / sizeof(gradients[0]);
    const size_t checks = sizeof(additional) / sizeof(additional[0]);
    const size_t passed = static_cast<size_t>(std::count(gradients, gradients + cases, true));
    const size_t verified = static_cast<size_t>(std::count(additional, additional + checks, true));
    const bool ok = passed == cases && verified == checks;
    std::printf("\n=== ALL GRADCHECKS (%zu/%zu gradient cases, %zu/%zu additional checks): %s ===\n\n",
                passed, cases, verified, checks, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// ============================================================================
// Gate 3: CPU vs GPU Environment Parity (1,000 steps) + Raw Sim Throughput
// ============================================================================
static bool verify_env_parity(const MetalCtx& ctx, EnvType env_type) {
    const EnvSpec sp = get_env_spec(env_type);
    const uint32_t A = sp.act_spec.actor_out_dim;
    const uint32_t N = 64u;
    const uint32_t STEPS = 1000u;
    const uint64_t SEED = 1337ULL;

    Arena gpu_a, cpu_a;
    Tensor g_states, g_obs, g_act, g_rew, g_done, g_stats;
    gpu_a.reg_bytes(g_states, static_cast<size_t>(N) * sp.state_bytes);
    gpu_a.reg(g_obs,  {N, sp.obs_dim});
    gpu_a.reg(g_act,  {N}, sizeof(int32_t));
    gpu_a.reg(g_rew,  {N});
    gpu_a.reg(g_done, {N});
    gpu_a.reg_bytes(g_stats, sizeof(EpisodeStatsBuf));
    gpu_a.finalize(ctx.device, "parity_gpu");

    Tensor c_states, c_obs, c_act, c_rew, c_done, c_term, c_trunc, c_stats;
    cpu_a.reg_bytes(c_states, static_cast<size_t>(N) * sp.state_bytes);
    cpu_a.reg(c_obs,   {N, sp.obs_dim});
    cpu_a.reg(c_act,   {N}, sizeof(int32_t));
    cpu_a.reg(c_rew,   {N});
    cpu_a.reg(c_done,  {N});
    cpu_a.reg(c_term,  {N}, sizeof(uint8_t));
    cpu_a.reg(c_trunc, {N}, sizeof(uint8_t));
    cpu_a.reg_bytes(c_stats, sizeof(EpisodeStatsBuf));
    cpu_a.finalize(ctx.device, "parity_cpu");

    id<MTLComputePipelineState> pso_init = nil, pso_step = nil;
    if (env_type == EnvType::Squared) {
        pso_init = ctx.pso("env_squared_init");
        pso_step = ctx.pso("env_squared_step");
    } else if (env_type == EnvType::Snake) {
        pso_init = ctx.pso("env_snake_init");
        pso_step = ctx.pso("env_snake_step");
    } else {
        pso_init = ctx.pso("env_breakout_init");
        pso_step = ctx.pso("env_breakout_step");
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        EnvKernelParams ep{N, sp.obs_dim, (sp.obs_dim + 3u) & ~3u,
                           static_cast<uint32_t>(SEED & 0xFFFFFFFFu), static_cast<uint32_t>(SEED >> 32),
                           1u, A, 0.0f, 0u, 0u, 0u, 0u};
        [enc setBuffer:g_states.buf offset:g_states.offset_bytes atIndex:0];
        [enc setBuffer:g_obs.buf    offset:g_obs.offset_bytes    atIndex:1];
        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
        dispatch_1d(enc, pso_init, N);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    for (uint32_t i = 0; i < N; ++i) {
        if (env_type == EnvType::Squared)
            squared_init_one(&c_states.ptr<SquaredState>()[i], c_obs.host_ptr + i * sp.obs_dim, SEED, i);
        else if (env_type == EnvType::Snake)
            snake_init_one(&c_states.ptr<SnakeState>()[i], c_obs.host_ptr + i * sp.obs_dim, SEED, i);
        else
            breakout_init_one(&c_states.ptr<BreakoutState>()[i], c_obs.host_ptr + i * sp.obs_dim, SEED, i);
    }

    double max_obs_diff = 0.0, max_rew_diff = 0.0, max_done_diff = 0.0;
    for (size_t i = 0; i < g_obs.numel; ++i)
        max_obs_diff = std::max(max_obs_diff, static_cast<double>(std::fabs(g_obs.host_ptr[i] - c_obs.host_ptr[i])));

    Pcg32 act_rng;
    pcg32_seed(&act_rng, 55555ULL, 99ULL);

    for (uint32_t step = 0; step < STEPS; ++step) {
        for (uint32_t i = 0; i < N; ++i) {
            int32_t a = static_cast<int32_t>(pcg32_bounded(&act_rng, A));
            g_act.i32_ptr()[i] = a;
            c_act.i32_ptr()[i] = a;
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            EnvKernelParams ep{N, sp.obs_dim, (sp.obs_dim + 3u) & ~3u, 0u, 0u, 1u, A, 0.0f, 0u, 0u, 0u, 0u};
            [enc setBuffer:g_states.buf offset:g_states.offset_bytes atIndex:0];
            [enc setBuffer:g_act.buf    offset:g_act.offset_bytes    atIndex:1];
            [enc setBuffer:g_obs.buf    offset:g_obs.offset_bytes    atIndex:2];
            [enc setBuffer:g_rew.buf    offset:g_rew.offset_bytes    atIndex:3];
            [enc setBuffer:g_done.buf   offset:g_done.offset_bytes   atIndex:4];
            [enc setBuffer:g_stats.buf  offset:g_stats.offset_bytes  atIndex:5];
            [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            dispatch_1d(enc, pso_step, N);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }

        for (uint32_t i = 0; i < N; ++i) {
            if (env_type == EnvType::Squared)
                squared_step_one(&c_states.ptr<SquaredState>()[i], c_act.i32_ptr()[i],
                                 c_obs.host_ptr + i * sp.obs_dim, &c_rew.host_ptr[i],
                                 &c_term.u8_ptr()[i], &c_trunc.u8_ptr()[i], &c_done.host_ptr[i],
                                 c_stats.ptr<EpisodeStatsBuf>());
            else if (env_type == EnvType::Snake)
                snake_step_one(&c_states.ptr<SnakeState>()[i], c_act.i32_ptr()[i],
                               c_obs.host_ptr + i * sp.obs_dim, &c_rew.host_ptr[i],
                               &c_term.u8_ptr()[i], &c_trunc.u8_ptr()[i], &c_done.host_ptr[i],
                               c_stats.ptr<EpisodeStatsBuf>());
            else
                breakout_step_one(&c_states.ptr<BreakoutState>()[i], c_act.i32_ptr()[i],
                                  c_obs.host_ptr + i * sp.obs_dim, &c_rew.host_ptr[i],
                                  &c_term.u8_ptr()[i], &c_trunc.u8_ptr()[i], &c_done.host_ptr[i],
                                  c_stats.ptr<EpisodeStatsBuf>());
        }

        for (size_t i = 0; i < g_obs.numel; ++i)
            max_obs_diff = std::max(max_obs_diff, static_cast<double>(std::fabs(g_obs.host_ptr[i] - c_obs.host_ptr[i])));
        for (uint32_t i = 0; i < N; ++i) {
            max_rew_diff  = std::max(max_rew_diff,  static_cast<double>(std::fabs(g_rew.host_ptr[i]  - c_rew.host_ptr[i])));
            max_done_diff = std::max(max_done_diff, static_cast<double>(std::fabs(g_done.host_ptr[i] - c_done.host_ptr[i])));
        }
    }

    uint32_t g_eps = g_stats.ptr<EpisodeStatsBuf>()->write_idx;
    uint32_t c_eps = c_stats.ptr<EpisodeStatsBuf>()->write_idx;
    bool ok = (max_obs_diff < 1e-5) && (max_rew_diff < 1e-5) && (max_done_diff < 1e-5) && (g_eps == c_eps);
    std::printf("%-10s | obs_diff=%.2e | rew_diff=%.2e | done_diff=%.2e | eps(C/G)=%u/%u | %s\n",
                sp.name.c_str(), max_obs_diff, max_rew_diff, max_done_diff, c_eps, g_eps, ok ? "PASS" : "FAIL");
    return ok;
}

// Times both backends from the same start states with the same actions. The GPU's buffers are cleared first and must end
// equal to the CPU's, bit for bit, so a backend that skips, repeats or fails its work gets no rate.
static bool bench_raw_env(const MetalCtx& ctx, EnvType env_type) {
    const EnvSpec sp = get_env_spec(env_type);
    const uint32_t A = sp.act_spec.actor_out_dim;
    const uint32_t counts[3] = {4096u, 16384u, 65536u};
    const uint32_t steps = 128u;
    bool ok = true;

    id<MTLComputePipelineState> pso_init = nil, pso_step = nil;
    if (env_type == EnvType::Squared) { pso_init = ctx.pso("env_squared_init"); pso_step = ctx.pso("env_squared_step"); }
    else if (env_type == EnvType::Snake) { pso_init = ctx.pso("env_snake_init"); pso_step = ctx.pso("env_snake_step"); }
    else { pso_init = ctx.pso("env_breakout_init"); pso_step = ctx.pso("env_breakout_step"); }

    for (uint32_t N : counts) {
        Arena a;
        Tensor states, obs, act, rew, done, term, trunc, stats;
        a.reg_bytes(states, static_cast<size_t>(N) * sp.state_bytes);
        a.reg(obs,   {N, sp.obs_dim});
        a.reg(act,   {N}, sizeof(int32_t));
        a.reg(rew,   {N});
        a.reg(done,  {N});
        a.reg(term,  {N}, sizeof(uint8_t));
        a.reg(trunc, {N}, sizeof(uint8_t));
        a.reg_bytes(stats, sizeof(EpisodeStatsBuf));
        a.finalize(ctx.device, "raw_bench");

        Pcg32 rng;
        pcg32_seed(&rng, 777ULL, N);
        for (uint32_t i = 0; i < N; ++i) act.i32_ptr()[i] = static_cast<int32_t>(pcg32_bounded(&rng, A));

        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        const uint32_t chunks = 10u;
        dispatch_apply(chunks, q, ^(size_t c) {
            uint32_t lo = static_cast<uint32_t>((static_cast<uint64_t>(N) * c) / chunks);
            uint32_t hi = static_cast<uint32_t>((static_cast<uint64_t>(N) * (c + 1)) / chunks);
            for (uint32_t i = lo; i < hi; ++i) {
                if (env_type == EnvType::Squared)
                    squared_init_one(&states.ptr<SquaredState>()[i], obs.host_ptr + static_cast<size_t>(i) * sp.obs_dim, 42ULL, i);
                else if (env_type == EnvType::Snake)
                    snake_init_one(&states.ptr<SnakeState>()[i], obs.host_ptr + static_cast<size_t>(i) * sp.obs_dim, 42ULL, i);
                else
                    breakout_init_one(&states.ptr<BreakoutState>()[i], obs.host_ptr + static_cast<size_t>(i) * sp.obs_dim, 42ULL, i);
            }
        });

        double c0 = t_now_sec();
        for (uint32_t st = 0; st < steps; ++st) {
            dispatch_apply(chunks, q, ^(size_t c) {
                uint32_t lo = static_cast<uint32_t>((static_cast<uint64_t>(N) * c) / chunks);
                uint32_t hi = static_cast<uint32_t>((static_cast<uint64_t>(N) * (c + 1)) / chunks);
                for (uint32_t i = lo; i < hi; ++i) {
                    if (env_type == EnvType::Squared)
                        squared_step_one(&states.ptr<SquaredState>()[i], act.i32_ptr()[i],
                                         obs.host_ptr + static_cast<size_t>(i) * sp.obs_dim, &rew.host_ptr[i],
                                         &term.u8_ptr()[i], &trunc.u8_ptr()[i], &done.host_ptr[i], stats.ptr<EpisodeStatsBuf>());
                    else if (env_type == EnvType::Snake)
                        snake_step_one(&states.ptr<SnakeState>()[i], act.i32_ptr()[i],
                                       obs.host_ptr + static_cast<size_t>(i) * sp.obs_dim, &rew.host_ptr[i],
                                       &term.u8_ptr()[i], &trunc.u8_ptr()[i], &done.host_ptr[i], stats.ptr<EpisodeStatsBuf>());
                    else
                        breakout_step_one(&states.ptr<BreakoutState>()[i], act.i32_ptr()[i],
                                          obs.host_ptr + static_cast<size_t>(i) * sp.obs_dim, &rew.host_ptr[i],
                                          &term.u8_ptr()[i], &trunc.u8_ptr()[i], &done.host_ptr[i], stats.ptr<EpisodeStatsBuf>());
                }
            });
        }
        double cpu_sps = (static_cast<double>(N) * steps) / (t_now_sec() - c0);

        auto outputs = [&] {
            std::vector<float> v(obs.host_ptr, obs.host_ptr + obs.numel);
            v.insert(v.end(), rew.host_ptr, rew.host_ptr + N);
            v.insert(v.end(), done.host_ptr, done.host_ptr + N);
            v.push_back(static_cast<float>(stats.ptr<EpisodeStatsBuf>()->write_idx));
            return v;
        };
        const std::vector<float> cpu_out = outputs();
        std::memset(states.ptr<uint8_t>(), 0, static_cast<size_t>(N) * sp.state_bytes);
        std::memset(obs.host_ptr, 0, obs.numel * sizeof(float));
        std::memset(rew.host_ptr, 0, N * sizeof(float));
        std::memset(done.host_ptr, 0, N * sizeof(float));
        std::memset(stats.ptr<EpisodeStatsBuf>(), 0, sizeof(EpisodeStatsBuf));

        @autoreleasepool {
            id<MTLCommandBuffer> initCmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [initCmd computeCommandEncoder];
            EnvKernelParams ep{N, sp.obs_dim, (sp.obs_dim + 3u) & ~3u, 42u, 0u, 1u, A, 0.0f, 0u, 0u, 0u, 0u};
            [enc setBuffer:states.buf offset:states.offset_bytes atIndex:0];
            [enc setBuffer:obs.buf    offset:obs.offset_bytes    atIndex:1];
            [enc setBytes:&ep length:sizeof(ep) atIndex:2];
            dispatch_1d(enc, pso_init, N);
            [enc endEncoding];
            [initCmd commit];
            [initCmd waitUntilCompleted];
        }

        double g0 = t_now_sec();
        bool gpu_ran = false;
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            EnvKernelParams ep{N, sp.obs_dim, (sp.obs_dim + 3u) & ~3u, 0u, 0u, 1u, A, 0.0f, 0u, 0u, 0u, 0u};
            [enc setBuffer:states.buf offset:states.offset_bytes atIndex:0];
            [enc setBuffer:act.buf    offset:act.offset_bytes    atIndex:1];
            [enc setBuffer:obs.buf    offset:obs.offset_bytes    atIndex:2];
            [enc setBuffer:rew.buf    offset:rew.offset_bytes    atIndex:3];
            [enc setBuffer:done.buf   offset:done.offset_bytes   atIndex:4];
            [enc setBuffer:stats.buf  offset:stats.offset_bytes  atIndex:5];
            [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            for (uint32_t st = 0; st < steps; ++st) dispatch_1d(enc, pso_step, N);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            gpu_ran = cmd.status == MTLCommandBufferStatusCompleted;
        }
        double gpu_sps = (static_cast<double>(N) * steps) / (t_now_sec() - g0);
        const std::vector<float> gpu_out = outputs();
        if (!gpu_ran || std::memcmp(cpu_out.data(), gpu_out.data(), cpu_out.size() * sizeof(float)) != 0) {
            std::printf("%-10s | envs=%6u | FAIL: %s, so there is no rate\n", sp.name.c_str(), N,
                        gpu_ran ? "the GPU's outputs differ from the CPU's" : "the GPU command buffer failed");
            ok = false;
            continue;
        }
        std::printf("%-10s | envs=%6u | CPU GCD: %11.2f M SPS | GPU Metal: %11.2f M SPS | GPU/CPU: %5.2fx\n",
                    sp.name.c_str(), N, cpu_sps / 1e6, gpu_sps / 1e6, gpu_sps / cpu_sps);
    }
    return ok;
}

static bool verify_physics2d_parity(const MetalCtx& ctx) {
    // Run identical 200-step 3-body rigid simulation (fluid current + spring joint + circle-circle
    // + circle-AABB + arena bounds + circle/AABB raycasts) on CPU C11 vs Metal GPU via shaders/physics2d.h!
    const uint32_t N = 64u, STEPS = 200u, OUT_D = 14u;
    std::string sdir = ctx.locate_shader_dir();
    std::string p2_src = MetalCtx::read_text_file(sdir + "/physics2d.h");
    std::string ksrc = p2_src + R"(
        kernel void p2_parity_test(device float* out [[buffer(0)]], constant uint32_t& N [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
            if (tid >= N) return;
            float f = (float)tid / (float)N;
            P2Body a = p2_body_make(-0.55f + 0.25f * f, -0.30f + 0.40f * f, 1.0f, 0.12f, 0.45f, 0.35f);
            P2Body b = p2_body_make( 0.10f - 0.15f * f,  0.15f - 0.20f * f, 2.2f, 0.16f, 0.30f, 0.50f);
            P2Body c = p2_body_make( 0.50f,             -0.45f + 0.55f * f, 1.5f, 0.11f, 0.60f, 0.25f);
            a.vx = 0.6f; b.vy = -0.3f; c.vx = -0.45f;
            P2Aabb rock = p2_aabb_make(-0.18f, -0.22f, 0.22f, 0.14f);
            for (uint32_t s = 0u; s < 200u; ++s) {
                float fx = (s < 100u) ? 2.4f : -1.5f;
                float fy = (s & 1u) ? 0.9f : -0.4f;
                p2_apply_fluid_current(&a, 0.35f, -0.25f, 1.2f, 0.6f, 0.025f);
                p2_apply_fluid_current(&b, 0.35f, -0.25f, 1.5f, 0.8f, 0.025f);
                p2_apply_fluid_current(&c, 0.35f, -0.25f, 1.0f, 0.5f, 0.025f);
                p2_apply_spring_joint(&a, &b, 0.34f, 22.0f, 3.5f, 14.0f, 0.025f, 1);
                p2_integrate(&a, fx, fy, 0.025f, 0.25f);
                p2_integrate(&b, 0.0f, 0.0f, 0.025f, 0.30f);
                p2_integrate(&c, -0.3f, 0.2f, 0.025f, 0.20f);
                p2_collide_circle_circle(&a, &b);
                p2_collide_circle_circle(&a, &c);
                p2_collide_circle_circle(&b, &c);
                p2_collide_circle_aabb(&a, rock, 0.35f, 0.40f);
                p2_collide_circle_aabb(&b, rock, 0.35f, 0.40f);
                p2_collide_circle_aabb(&c, rock, 0.35f, 0.40f);
                p2_collide_arena_bounds(&a, -1.0f, -1.0f, 1.0f, 1.0f);
                p2_collide_arena_bounds(&b, -1.0f, -1.0f, 1.0f, 1.0f);
                p2_collide_arena_bounds(&c, -1.0f, -1.0f, 1.0f, 1.0f);
            }
            float rc = p2_raycast_circle(a.x, a.y, 0.70710678f, 0.70710678f, 2.0f, c.x, c.y, c.radius);
            float rb = p2_raycast_aabb(a.x, a.y, 0.70710678f, -0.70710678f, 2.0f, rock);
            device float* dst = out + (size_t)tid * 14u;
            dst[0]=a.x; dst[1]=a.y; dst[2]=a.vx; dst[3]=a.vy;
            dst[4]=b.x; dst[5]=b.y; dst[6]=b.vx; dst[7]=b.vy;
            dst[8]=c.x; dst[9]=c.y; dst[10]=c.vx; dst[11]=c.vy;
            dst[12]=rc; dst[13]=rb;
        }
    )";
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    use_precise_math(opts);
    NSError* err = nil;
    id<MTLLibrary> lib = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:ksrc.c_str()] options:opts error:&err];
    if (!lib) {
        std::printf("  PHYSICS2D PARITY: FAIL (Metal compile error: %s)\n", err ? [[err localizedDescription] UTF8String] : "?");
        return false;
    }
    id<MTLComputePipelineState> pso = [ctx.device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"p2_parity_test"] error:&err];
    Arena gpu_ar;
    Tensor gpu_out;
    gpu_ar.reg(gpu_out, {N, OUT_D});
    gpu_ar.finalize(ctx.device, "p2_parity");
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setBuffer:gpu_out.buf offset:gpu_out.offset_bytes atIndex:0];
        [enc setBytes:&N length:sizeof(N) atIndex:1];
        dispatch_1d(enc, pso, N, 64u);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    float max_diff = 0.0f;
    for (uint32_t tid = 0; tid < N; ++tid) {
        float f = static_cast<float>(tid) / static_cast<float>(N);
        P2Body a = p2_body_make(-0.55f + 0.25f * f, -0.30f + 0.40f * f, 1.0f, 0.12f, 0.45f, 0.35f);
        P2Body b = p2_body_make( 0.10f - 0.15f * f,  0.15f - 0.20f * f, 2.2f, 0.16f, 0.30f, 0.50f);
        P2Body c = p2_body_make( 0.50f,             -0.45f + 0.55f * f, 1.5f, 0.11f, 0.60f, 0.25f);
        a.vx = 0.6f; b.vy = -0.3f; c.vx = -0.45f;
        P2Aabb rock = p2_aabb_make(-0.18f, -0.22f, 0.22f, 0.14f);
        for (uint32_t s = 0u; s < STEPS; ++s) {
            float fx = (s < 100u) ? 2.4f : -1.5f;
            float fy = (s & 1u) ? 0.9f : -0.4f;
            p2_apply_fluid_current(&a, 0.35f, -0.25f, 1.2f, 0.6f, 0.025f);
            p2_apply_fluid_current(&b, 0.35f, -0.25f, 1.5f, 0.8f, 0.025f);
            p2_apply_fluid_current(&c, 0.35f, -0.25f, 1.0f, 0.5f, 0.025f);
            p2_apply_spring_joint(&a, &b, 0.34f, 22.0f, 3.5f, 14.0f, 0.025f, 1);
            p2_integrate(&a, fx, fy, 0.025f, 0.25f);
            p2_integrate(&b, 0.0f, 0.0f, 0.025f, 0.30f);
            p2_integrate(&c, -0.3f, 0.2f, 0.025f, 0.20f);
            p2_collide_circle_circle(&a, &b);
            p2_collide_circle_circle(&a, &c);
            p2_collide_circle_circle(&b, &c);
            p2_collide_circle_aabb(&a, rock, 0.35f, 0.40f);
            p2_collide_circle_aabb(&b, rock, 0.35f, 0.40f);
            p2_collide_circle_aabb(&c, rock, 0.35f, 0.40f);
            p2_collide_arena_bounds(&a, -1.0f, -1.0f, 1.0f, 1.0f);
            p2_collide_arena_bounds(&b, -1.0f, -1.0f, 1.0f, 1.0f);
            p2_collide_arena_bounds(&c, -1.0f, -1.0f, 1.0f, 1.0f);
        }
        float rc = p2_raycast_circle(a.x, a.y, 0.70710678f, 0.70710678f, 2.0f, c.x, c.y, c.radius);
        float rb = p2_raycast_aabb(a.x, a.y, 0.70710678f, -0.70710678f, 2.0f, rock);
        float cpu[OUT_D] = {a.x, a.y, a.vx, a.vy, b.x, b.y, b.vx, b.vy, c.x, c.y, c.vx, c.vy, rc, rb};
        const float* gp = gpu_out.host_ptr + static_cast<size_t>(tid) * OUT_D;
        for (uint32_t k = 0; k < OUT_D; ++k) max_diff = std::max(max_diff, std::fabs(cpu[k] - gp[k]));
    }
    bool pass = (max_diff < 1e-4f);
    std::printf("  %-10s (physics2d.h 200-step C11 vs Metal): max_diff=%.3e | %s\n",
                "physics2d", max_diff, pass ? "PASS" : "FAIL");
    return pass;
}

static bool verify_xpbd_parity(const MetalCtx& ctx) {
    // Runs the single-source xp_selftest_chain() (hinges + limits + damping + friction contacts)
    // on CPU C11 and on Metal for 64 initial conditions x 600 substeps and compares final states.
    const uint32_t N = 64u, OUT_D = 12u;
    const int STEPS = 600;
    std::string sdir = ctx.locate_shader_dir();
    std::string src = "#define XP_ENABLE_SELFTEST 1\n" + MetalCtx::read_text_file(sdir + "/xpbd.h") + R"(
        kernel void xp_parity_test(device float* out [[buffer(0)]], constant uint32_t& N [[buffer(1)]],
                                   constant int& steps [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
            if (tid >= N) return;
            float tmp[12];
            xp_selftest_chain((float)tid / (float)N, steps, tmp);
            for (uint k = 0u; k < 12u; ++k) out[tid * 12u + k] = tmp[k];
        }
    )";
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    use_precise_math(opts);
    NSError* err = nil;
    id<MTLLibrary> lib = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
    if (!lib) {
        std::printf("  XPBD PARITY: FAIL (Metal compile error: %s)\n", err ? [[err localizedDescription] UTF8String] : "?");
        return false;
    }
    id<MTLComputePipelineState> pso = [ctx.device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"xp_parity_test"] error:&err];
    Arena ar;
    Tensor gout;
    ar.reg(gout, {N, OUT_D});
    ar.finalize(ctx.device, "xp_parity");
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setBuffer:gout.buf offset:gout.offset_bytes atIndex:0];
        [enc setBytes:&N length:sizeof(N) atIndex:1];
        [enc setBytes:&STEPS length:sizeof(STEPS) atIndex:2];
        dispatch_1d(enc, pso, N, 64u);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
    float max_diff = 0.0f;
    bool finite = true;
    float min_y = 1e9f;
    for (uint32_t tid = 0; tid < N; ++tid) {
        float cpu[12];
        xp_selftest_chain(static_cast<float>(tid) / static_cast<float>(N), STEPS, cpu);
        const float* gp = gout.host_ptr + static_cast<size_t>(tid) * OUT_D;
        for (uint32_t k = 0; k < OUT_D; ++k) {
            if (!std::isfinite(cpu[k]) || !std::isfinite(gp[k])) finite = false;
            max_diff = std::max(max_diff, std::fabs(cpu[k] - gp[k]));
        }
        min_y = std::min({min_y, cpu[1], cpu[5], cpu[9]});
    }
    bool pass = finite && (max_diff < 1e-3f) && (min_y > -0.05f);
    std::printf("  %-10s (xpbd.h 3-link chain, 600 substeps, C11 vs Metal): max_diff=%.3e | min_body_y=%.3f | %s\n",
                "xpbd", max_diff, min_y, pass ? "PASS" : "FAIL");
    return pass;
}

int run_env_tests(const MetalCtx& ctx) {
    std::printf("\n====================================================================\n");
    std::printf("  METALPUFFER CPU vs GPU ENV PARITY TEST (64 envs x 1,000 steps)\n");
    std::printf("====================================================================\n");
    bool ok = true;
    ok &= verify_env_parity(ctx, EnvType::Squared);
    ok &= verify_env_parity(ctx, EnvType::Snake);
    ok &= verify_env_parity(ctx, EnvType::Breakout);
    ok &= verify_physics2d_parity(ctx);
    ok &= verify_xpbd_parity(ctx);

    std::printf("\n====================================================================\n");
    std::printf("  RAW ENVIRONMENT STEPPING THROUGHPUT (CPU GCD vs GPU Metal)\n");
    std::printf("====================================================================\n");
    ok = bench_raw_env(ctx, EnvType::Squared) && ok;
    ok = bench_raw_env(ctx, EnvType::Snake) && ok;
    ok = bench_raw_env(ctx, EnvType::Breakout) && ok;
    std::printf("====================================================================\n\n");
    return ok ? 0 : 1;
}

static bool profile_mode(const MetalCtx& ctx, bool use_fp16, uint32_t arch_type, bool priv) {
    const uint32_t B = 4096u, T = 32u, MB = 1024u, N = T * MB, H = 128u, L = 2u, obs_dim = 37u;
    PufferNet net;
    net.init(ctx, obs_dim, H, L, ActionSpec::discrete(3u), B, T, MB, 42ULL, use_fp16, false, ConvSpec{}, false, 0u, arch_type, priv);

    Arena aux;
    Tensor dones, norm_p, metrics;
    aux.reg(dones,  {N});
    aux.reg(norm_p, {128u});
    aux.reg_bytes(metrics, sizeof(PpoMetricsBuf));
    aux.finalize(ctx.device, "prof_aux");

    bool ok = true;
    auto measure = [&](const char* label, int iters, auto&& encode_fn) {
        @autoreleasepool {
            id<MTLCommandBuffer> c = [ctx.queue commandBuffer];
            for (int w = 0; w < 3; ++w) encode_fn(c);
            [c commit]; [c waitUntilCompleted];
        }
        double ms = 0.0;
        @autoreleasepool {
            id<MTLCommandBuffer> c = [ctx.queue commandBuffer];
            for (int i = 0; i < iters; ++i) encode_fn(c);
            [c commit]; [c waitUntilCompleted];
            if (c.status != MTLCommandBufferStatusCompleted) {  // its GPU time is not a cost
                std::printf("  %-38s : FAIL (the command buffer failed)\n", label);
                ok = false;
                return;
            }
            ms = ((c.GPUEndTime - c.GPUStartTime) * 1000.0) / iters;
        }
        std::printf("  %-38s : %6.3f ms/call\n", label, ms);
    };

    const uint32_t gw_silu = use_fp16 ? (H >> 2u) : H;
    const uint32_t gw_scan = use_fp16 ? (H >> 1u) : H;
    std::printf("\n=== M4 GPU Per-Stage Profile [%s | %s | %s] (N=%u, MB=%u, T=%u, H=%u, L=%u) ===\n",
                (arch_type == ARCH_MLP) ? "MLP" : "MinGRU",
                use_fp16 ? "FP16" : "FP32",
                priv ? "Private" : "Shared",
                N, MB, T, H, L);
    measure("Train Forward (total)", 10, [&](id<MTLCommandBuffer> c) { net.encode_train_forward(c, dones); });
    if (use_fp16) {
        measure("  fwd: SGM Enc [32768x40->128]+SiLU", 10, [&](id<MTLCommandBuffer> c) {
            id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
            SgmGemmParams sp{N, H, net.enc_in_pad, 1u};
            [e setBuffer:net.t_obs.buf offset:net.t_obs.offset_bytes atIndex:0];
            [e setBuffer:net.active_weights_buf() offset:net.active_weight_offset(net.W_enc) atIndex:1];
            [e setBuffer:net.b_enc.buf offset:net.b_enc.offset_bytes atIndex:2];
            [e setBuffer:net.t_layer_in[0].buf offset:net.t_layer_in[0].offset_bytes atIndex:3];
            [e setBuffer:net.t_enc_u.buf offset:net.t_enc_u.offset_bytes atIndex:4];
            [e setBytes:&sp length:sizeof(sp) atIndex:5];
            dispatch_groups_2d(e, net.pso_sgm_bias_silu, (H + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);
            [e endEncoding];
        });
    } else {
        measure("  fwd: Enc GEMM [32768x40->128]", 10, [&](id<MTLCommandBuffer> c) {
            [net.gemm_t_enc_fwd encodeToCommandBuffer:c leftMatrix:net.m_t_obs rightMatrix:net.m_W_enc resultMatrix:net.m_t_enc_u];
        });
        measure("  fwd: bias_silu_fwd", 10, [&](id<MTLCommandBuffer> c) {
            id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
            BiasActParams bp{N, H, H, 1.0f};
            [e setBuffer:net.t_enc_u.buf offset:net.t_enc_u.offset_bytes atIndex:0];
            [e setBuffer:net.b_enc.buf offset:net.b_enc.offset_bytes atIndex:1];
            [e setBuffer:net.t_layer_in[0].buf offset:net.t_layer_in[0].offset_bytes atIndex:2];
            [e setBytes:&bp length:sizeof(bp) atIndex:3];
            dispatch_2d(e, net.pso_bias_silu_fwd, gw_silu, N, 32u, 8u);
            [e endEncoding];
        });
    }
    if (arch_type == ARCH_MINGRU) {
        measure("  fwd: Blk GEMM [32768x128->384]", 10, [&](id<MTLCommandBuffer> c) {
            [net.gemm_t_blk_fwd encodeToCommandBuffer:c leftMatrix:net.m_t_layer_in[0] rightMatrix:net.m_W_blk[0] resultMatrix:net.m_t_blk_proj[0]];
        });
        measure("  fwd: fused MG+HW scan (1L)", 10, [&](id<MTLCommandBuffer> c) {
            id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
            MinGRUParams mp_p{T, MB, H};
            [e setBuffer:net.t_blk_proj[0].buf offset:net.t_blk_proj[0].offset_bytes atIndex:0];
            [e setBuffer:net.layers[0].b_blk.buf offset:net.layers[0].b_blk.offset_bytes atIndex:1];
            [e setBuffer:net.t_layer_in[0].buf offset:net.t_layer_in[0].offset_bytes atIndex:2];
            [e setBuffer:net.t_h0[0].buf offset:net.t_h0[0].offset_bytes atIndex:3];
            [e setBuffer:dones.buf offset:dones.offset_bytes atIndex:4];
            [e setBuffer:net.t_mg_out[0].buf offset:net.t_mg_out[0].offset_bytes atIndex:5];
            [e setBuffer:net.t_layer_in[1].buf offset:net.t_layer_in[1].offset_bytes atIndex:6];
            [e setBytes:&mp_p length:sizeof(mp_p) atIndex:7];
            dispatch_2d(e, net.pso_blk_scan_fwd, gw_scan, MB, 32u, 8u);
            [e endEncoding];
        });
    } else if (use_fp16) {
        measure("  fwd: SGM Blk [32768x128->128]+SiLU", 10, [&](id<MTLCommandBuffer> c) {
            id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
            SgmGemmParams sp{N, H, H, 1u};
            [e setBuffer:net.t_layer_in[0].buf offset:net.t_layer_in[0].offset_bytes atIndex:0];
            [e setBuffer:net.active_weights_buf() offset:net.active_weight_offset(net.layers[0].W_blk) atIndex:1];
            [e setBuffer:net.layers[0].b_blk.buf offset:net.layers[0].b_blk.offset_bytes atIndex:2];
            [e setBuffer:net.t_layer_in[1].buf offset:net.t_layer_in[1].offset_bytes atIndex:3];
            [e setBuffer:net.t_blk_proj[0].buf offset:net.t_blk_proj[0].offset_bytes atIndex:4];
            [e setBytes:&sp length:sizeof(sp) atIndex:5];
            dispatch_groups_2d(e, net.pso_sgm_bias_silu, (H + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);
            [e endEncoding];
        });
    }
    measure("Train Backward (total)", 10, [&](id<MTLCommandBuffer> c) { net.encode_train_backward(c, dones); });
    measure("  opt: grad_norm + AdamW (single)", 10, [&](id<MTLCommandBuffer> c) {
        const AdamWParams ap{net.padded_param_count(), 128u, 3e-3f, 0.9f, 0.999f, 1e-5f, 0.0f, 0.5f, 10.0f, 1000.0f};
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        [e setBuffer:net.grads_arena.buf offset:0 atIndex:0];
        [e setBuffer:norm_p.buf offset:norm_p.offset_bytes atIndex:1];
        [e setBytes:&ap length:sizeof(ap) atIndex:2];
        dispatch_groups(e, ctx.pso("grad_norm_sq_p1"), 128u, 256u);
        if (use_fp16) {
            [e setBuffer:net.weights_arena.buf offset:0 atIndex:0];
            [e setBuffer:net.weights_f16_arena.buf offset:0 atIndex:1];
            [e setBuffer:net.grads_arena.buf offset:0 atIndex:2];
            [e setBuffer:net.opt_m_arena.buf offset:0 atIndex:3];
            [e setBuffer:net.opt_v_arena.buf offset:0 atIndex:4];
            [e setBuffer:norm_p.buf offset:norm_p.offset_bytes atIndex:5];
            [e setBuffer:metrics.buf offset:metrics.offset_bytes atIndex:6];
            [e setBytes:&ap length:sizeof(ap) atIndex:7];
            dispatch_1d(e, ctx.pso("adamw_fused_clip_step_f16"), net.padded_param_count(), 256u);
        } else {
            [e setBuffer:net.weights_arena.buf offset:0 atIndex:0];
            [e setBuffer:net.grads_arena.buf offset:0 atIndex:1];
            [e setBuffer:net.opt_m_arena.buf offset:0 atIndex:2];
            [e setBuffer:net.opt_v_arena.buf offset:0 atIndex:3];
            [e setBuffer:norm_p.buf offset:norm_p.offset_bytes atIndex:4];
            [e setBuffer:metrics.buf offset:metrics.offset_bytes atIndex:5];
            [e setBytes:&ap length:sizeof(ap) atIndex:6];
            dispatch_1d(e, ctx.pso("adamw_fused_clip_step"), net.padded_param_count(), 256u);
        }
        [e endEncoding];
    });
    return ok;
}

int run_profile_bench(const MetalCtx& ctx) {
    bool ok = profile_mode(ctx, true, ARCH_MINGRU, false);
    ok = profile_mode(ctx, true, ARCH_MINGRU, true) && ok;
    ok = profile_mode(ctx, true, ARCH_MLP,    true) && ok;
    std::printf("====================================================================\n\n");
    return ok ? 0 : 1;
}

} // namespace mp
