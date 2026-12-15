#include "common.h"

// ============================================================================
// Fused Generalized Advantage Estimation (GAE) — Always FP32
// ============================================================================
kernel void gae_compute(
    device const float* rewards    [[buffer(0)]],
    device const float* values     [[buffer(1)]],
    device const float* dones      [[buffer(2)]],
    device const float* last_value [[buffer(3)]],
    device float*       advantages [[buffer(4)]],
    device float*       returns    [[buffer(5)]],
    constant GaeParams& p          [[buffer(6)]],
    uint b [[thread_position_in_grid]]
) {
    if (b >= p.B) return;
    uint T = p.T;
    uint B = p.B;
    float gamma = p.gamma;
    float lam = p.gae_lambda;
    float gae = 0.0f;

    for (int t = (int)T - 1; t >= 0; --t) {
        uint idx = (uint)t * B + b;
        float next_val = (t == (int)T - 1) ? last_value[b] : values[((uint)t + 1u) * B + b];
        float next_nonterm = 1.0f - dones[((uint)t + 1u) * B + b];
        float val = values[idx];
        float delta = rewards[idx] + gamma * next_val * next_nonterm - val;
        gae = delta + gamma * lam * next_nonterm * gae;
        advantages[idx] = gae;
        returns[idx] = gae + val;
    }
}

// ============================================================================
// Sequence-Preserving Minibatch Gather (Supports optional obs_rms & multi-dim actions)
// ============================================================================
kernel void gather_minibatch_obs(
    device const float*    obs_src [[buffer(0)]],
    device const uint32_t* perm    [[buffer(1)]],
    device float*          obs_dst [[buffer(2)]],
    device const float*    rms_m   [[buffer(3)]],
    device const float*    rms_is  [[buffer(4)]],
    constant GatherParams& p       [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = p.T * p.MB * p.obs_dim_pad;
    if (tid >= total) return;
    uint d = tid % p.obs_dim_pad;
    uint tmp = tid / p.obs_dim_pad;
    uint mb = tmp % p.MB;
    uint t = tmp / p.MB;
    uint src_b = perm[p.mb_offset + mb];
    float v = 0.0f;
    if (d < p.obs_dim) {
        v = obs_src[(t * p.B_total + src_b) * p.obs_dim + d];
        if (p.use_obs_rms != 0u) {
            v = clamp((v - rms_m[d]) * rms_is[d], -10.0f, 10.0f);
        }
    }
    obs_dst[tid] = v;
}

kernel void gather_minibatch_obs_f16(
    device const half4*    obs_src [[buffer(0)]],
    device const uint32_t* perm    [[buffer(1)]],
    device half4*          obs_dst [[buffer(2)]],
    device const float*    rms_m   [[buffer(3)]],
    device const float*    rms_is  [[buffer(4)]],
    constant GatherParams& p       [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint D4 = p.obs_dim_pad >> 2u;
    uint total = p.T * p.MB * D4;
    if (tid >= total) return;
    uint d4 = tid % D4;
    uint tmp = tid / D4;
    uint mb = tmp % p.MB;
    uint t = tmp / p.MB;
    uint src_b = perm[p.mb_offset + mb];
    half4 v4 = obs_src[(t * p.B_total + src_b) * D4 + d4];
    if (p.use_obs_rms != 0u) {
        uint base = d4 * 4u;
        float4 f = float4(v4);
        f.x = (base + 0u < p.obs_dim) ? clamp((f.x - rms_m[base + 0u]) * rms_is[base + 0u], -10.0f, 10.0f) : 0.0f;
        f.y = (base + 1u < p.obs_dim) ? clamp((f.y - rms_m[base + 1u]) * rms_is[base + 1u], -10.0f, 10.0f) : 0.0f;
        f.z = (base + 2u < p.obs_dim) ? clamp((f.z - rms_m[base + 2u]) * rms_is[base + 2u], -10.0f, 10.0f) : 0.0f;
        f.w = (base + 3u < p.obs_dim) ? clamp((f.w - rms_m[base + 3u]) * rms_is[base + 3u], -10.0f, 10.0f) : 0.0f;
        v4 = half4(f);
    }
    obs_dst[tid] = v4;
}

kernel void gather_minibatch_obs_f32_to_f16(
    device const float*    obs_src [[buffer(0)]],
    device const uint32_t* perm    [[buffer(1)]],
    device half*           obs_dst [[buffer(2)]],
    device const float*    rms_m   [[buffer(3)]],
    device const float*    rms_is  [[buffer(4)]],
    constant GatherParams& p       [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = p.T * p.MB * p.obs_dim_pad;
    if (tid >= total) return;
    uint d = tid % p.obs_dim_pad;
    uint tmp = tid / p.obs_dim_pad;
    uint mb = tmp % p.MB;
    uint t = tmp / p.MB;
    uint src_b = perm[p.mb_offset + mb];
    half v = half(0.0h);
    if (d < p.obs_dim) {
        float x = obs_src[(t * p.B_total + src_b) * p.obs_dim + d];
        if (p.use_obs_rms != 0u) {
            x = clamp((x - rms_m[d]) * rms_is[d], -10.0f, 10.0f);
        }
        v = half(x);
    }
    obs_dst[tid] = v;
}

kernel void gather_minibatch_scalars(
    device const uint32_t* act_src [[buffer(0)]], // int32 or float (raw 32-bit words, stride = action_stride)
    device const float*    lp_src  [[buffer(1)]],
    device const float*    val_src [[buffer(2)]],
    device const float*    dn_src  [[buffer(3)]],
    device const float*    adv_src [[buffer(4)]],
    device const float*    ret_src [[buffer(5)]],
    device const uint32_t* perm    [[buffer(6)]],
    device uint32_t*       act_dst [[buffer(7)]],
    device float*          lp_dst  [[buffer(8)]],
    device float*          val_dst [[buffer(9)]],
    device float*          dn_dst  [[buffer(10)]],
    device float*          adv_dst [[buffer(11)]],
    device float*          ret_dst [[buffer(12)]],
    constant GatherParams& p       [[buffer(13)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = p.T * p.MB;
    if (tid >= total) return;
    uint mb = tid % p.MB;
    uint t = tid / p.MB;
    uint src_b = perm[p.mb_offset + mb];
    uint src_idx = t * p.B_total + src_b;
    uint as = p.action_stride;
    for (uint k = 0u; k < as; ++k) {
        act_dst[tid * as + k] = act_src[src_idx * as + k];
    }
    lp_dst[tid]  = lp_src[src_idx];
    val_dst[tid] = val_src[src_idx];
    dn_dst[tid]  = dn_src[src_idx];
    adv_dst[tid] = adv_src[src_idx];
    ret_dst[tid] = ret_src[src_idx];
}

kernel void gather_minibatch_h0(
    device const float*    h0_src [[buffer(0)]],
    device const uint32_t* perm   [[buffer(1)]],
    device float*          h0_dst [[buffer(2)]],
    constant GatherParams& p      [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = p.L * p.MB * p.H;
    if (tid >= total) return;
    uint h = tid % p.H;
    uint tmp = tid / p.H;
    uint mb = tmp % p.MB;
    uint l = tmp / p.MB;
    uint src_b = perm[p.mb_offset + mb];
    h0_dst[tid] = h0_src[(l * p.B_total + src_b) * p.H + h];
}

kernel void gather_minibatch_h0_f16(
    device const half4*    h0_src [[buffer(0)]],
    device const uint32_t* perm   [[buffer(1)]],
    device half4*          h0_dst [[buffer(2)]],
    constant GatherParams& p      [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint H4 = p.H >> 2u;
    uint total = p.L * p.MB * H4;
    if (tid >= total) return;
    uint h4 = tid % H4;
    uint tmp = tid / H4;
    uint mb = tmp % p.MB;
    uint l = tmp / p.MB;
    uint src_b = perm[p.mb_offset + mb];
    h0_dst[tid] = h0_src[(l * p.B_total + src_b) * H4 + h4];
}

kernel void gather_minibatch_masks(
    device const uint8_t*  mask_src [[buffer(0)]],
    device const uint32_t* perm     [[buffer(1)]],
    device uint8_t*        mask_dst [[buffer(2)]],
    constant GatherParams& p        [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint O = p.actor_out_dim;
    uint total = p.T * p.MB * O;
    if (tid >= total) return;
    uint o   = tid % O;
    uint tmp = tid / O;
    uint mb  = tmp % p.MB;
    uint t   = tmp / p.MB;
    uint src_b = perm[p.mb_offset + mb];
    mask_dst[tid] = mask_src[(t * p.B_total + src_b) * O + o];
}

kernel void copy_u8(
    device const uint8_t* src   [[buffer(0)]],
    device uint8_t*       dst   [[buffer(1)]],
    constant uint32_t&    count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < count) dst[tid] = src[tid];
}

// ============================================================================
// Parallel Welford Advantage Normalization — Always FP32
// ============================================================================
struct WelfordTriplet { float n; float mean; float m2; };

static inline WelfordTriplet welford_merge(WelfordTriplet a, WelfordTriplet b) {
    if (b.n <= 0.0f) return a;
    if (a.n <= 0.0f) return b;
    float n = a.n + b.n;
    float delta = b.mean - a.mean;
    WelfordTriplet c;
    c.n = n;
    c.mean = a.mean + delta * (b.n / n);
    c.m2 = a.m2 + b.m2 + delta * delta * (a.n * b.n / n);
    return c;
}

kernel void adv_stats_p1(
    device const float*     adv      [[buffer(0)]],
    device float*           partials [[buffer(1)]],
    constant PpoLossParams& p        [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint num_groups [[threadgroups_per_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_n[256], s_m[256], s_m2[256];
    WelfordTriplet w = {0.0f, 0.0f, 0.0f};
    uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < p.N; i += stride) {
        float x = adv[i];
        w.n += 1.0f;
        float delta = x - w.mean;
        w.mean += delta / w.n;
        w.m2 += delta * (x - w.mean);
    }
    s_n[lid] = w.n; s_m[lid] = w.mean; s_m2[lid] = w.m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            WelfordTriplet c = welford_merge({s_n[lid], s_m[lid], s_m2[lid]}, {s_n[lid + s], s_m[lid + s], s_m2[lid + s]});
            s_n[lid] = c.n; s_m[lid] = c.mean; s_m2[lid] = c.m2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        partials[gid * 3u + 0u] = s_n[0];
        partials[gid * 3u + 1u] = s_m[0];
        partials[gid * 3u + 2u] = s_m2[0];
    }
}

kernel void adv_stats_p2(
    device const float*     partials [[buffer(0)]],
    device PpoMetricsBuf*   metrics  [[buffer(1)]],
    constant PpoLossParams& p        [[buffer(2)]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float s_n[64], s_m[64], s_m2[64];
    s_n[lid] = partials[lid * 3u + 0u]; s_m[lid] = partials[lid * 3u + 1u]; s_m2[lid] = partials[lid * 3u + 2u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) {
            WelfordTriplet c = welford_merge({s_n[lid], s_m[lid], s_m2[lid]}, {s_n[lid + s], s_m[lid + s], s_m2[lid + s]});
            s_n[lid] = c.n; s_m[lid] = c.mean; s_m2[lid] = c.m2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        if (p.normalize_adv != 0u && s_n[0] > 1.0f) {
            metrics->adv_mean = s_m[0];
            metrics->adv_inv_std = 1.0f / (sqrt(s_m2[0] / s_n[0]) + 1e-8f);
        } else {
            metrics->adv_mean = 0.0f;
            metrics->adv_inv_std = 1.0f;
        }
    }
}

static inline float mp_symlog(float x) {
    return copysign(log(1.0f + fabs(x)), x);
}

// ============================================================================
// Unified Fused PPO Clipped Loss + Exact Analytical Gradients
// Supports Discrete, MultiDiscrete, Action Masking, Continuous Gaussian, and Symlog Critic
// ============================================================================
static inline void ppo_sample_eval(
    device const float*     logits,
    device const float*     values,
    device const void*      actions_raw,
    device const float*     old_logprobs,
    device const float*     old_values,
    device const float*     advantages,
    device const float*     returns,
    device const float*     log_std_buf,
    device const uint8_t*   mb_masks,
    device const float*     ref_logits,
    device const float*     ref_log_std,
    float                   adv_mean,
    float                   adv_inv_std,
    uint                    i,
    constant PpoLossParams& p,
    thread float*           d_out_f32,    // [actor_out_dim]
    thread float*           d_val_out,
    thread float*           acc_dls,      // [MAX_CONT_DIM] accumulated in FP32
    thread float*           out_pg,
    thread float*           out_vf,
    thread float*           out_ent,
    thread float*           out_kl,
    thread float*           out_cf
) {
    uint O = p.actor_out_dim;
    uint base = i * O;
    float clip_c = p.clip_coef;
    float vf_c   = p.vf_coef;
    float ent_c  = p.ent_coef;
    float kl_c   = p.kl_coef;
    float adv    = (advantages[i] - adv_mean) * adv_inv_std;

    if (mp_is_continuous(p.action_type)) {
        uint D = p.action_branches;
        bool squashed = (p.action_type == ACT_CONTINUOUS_TANH);
        device const float* act_f = (device const float*)actions_raw + i * D;
        const float half_log_2pi = 0.9189385332f;
        float new_lp = 0.0f;
        float ent = 0.0f;
        float u_arr[MAX_CONT_DIM];
        float inv_std_arr[MAX_CONT_DIM];

        for (uint d = 0u; d < D; ++d) {
            float mu = logits[base + d];
            float ls = clamp(log_std_buf[d], -4.0f, 1.5f);
            float inv_s = exp(-ls);
            float raw_a = act_f[d];
            float log_det = 0.0f;
            if (squashed) {
                float ac = clamp(raw_a, -0.99991f, 0.99991f);
                raw_a = 0.5f * log((1.0f + ac) / (1.0f - ac));
                float ax = fabs(raw_a);
                log_det = 2.0f * (0.69314718056f - ax - log(1.0f + exp(-2.0f * ax)));
            }
            float u = (raw_a - mu) * inv_s;
            u_arr[d] = u;
            inv_std_arr[d] = inv_s;
            new_lp += -0.5f * u * u - ls - half_log_2pi - log_det;
            ent    += ls + 0.5f + half_log_2pi;
        }

        float log_ratio = new_lp - old_logprobs[i];
        float ratio = exp(clamp(log_ratio, -20.0f, 20.0f));
        float approx_kl = (ratio - 1.0f) - log_ratio;
        float clipfrac = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;

        float pg1 = -adv * ratio;
        bool pg_is_clipped = fabs(ratio - 1.0f) > clip_c;
        float pg2 = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
        float pg_loss = (pg_is_clipped && pg2 > pg1) ? pg2 : pg1;
        float g_logp  = (pg_is_clipped && pg2 > pg1) ? 0.0f : (-adv * ratio);

        float ref_kl_pen = 0.0f;
        for (uint d = 0u; d < D; ++d) {
            float dm = g_logp * u_arr[d] * inv_std_arr[d];
            float raw_ls = log_std_buf[d];
            bool in_bounds = (raw_ls > -4.0f && raw_ls < 1.5f);
            float dls = in_bounds ? (g_logp * (u_arr[d] * u_arr[d] - 1.0f) - ent_c) : 0.0f;

            if (kl_c > 0.0f) {
                float mu   = logits[base + d];
                float mu_r = ref_logits[base + d];
                float ls   = clamp(raw_ls, -4.0f, 1.5f);
                float ls_r = clamp(ref_log_std[d], -4.0f, 1.5f);
                float var   = exp(2.0f * ls);
                float inv_vr = exp(-2.0f * ls_r);
                float diff = mu - mu_r;
                ref_kl_pen += (ls_r - ls + 0.5f * (var + diff * diff) * inv_vr - 0.5f);
                dm += kl_c * diff * inv_vr;
                if (in_bounds) dls += kl_c * (var * inv_vr - 1.0f);
            }
            d_out_f32[d] = dm;
            acc_dls[d]  += dls;
        }
        *out_pg = pg_loss + kl_c * ref_kl_pen;
        *out_ent = ent; *out_kl = approx_kl; *out_cf = clipfrac;
    } else {
        uint K = p.action_branches;
        device const int32_t* act_i = (device const int32_t*)actions_raw + i * K;
        float probs[MAX_ACT_HEAD_DIM];
        float logps[MAX_ACT_HEAD_DIM];
        float ref_logps[MAX_ACT_HEAD_DIM];
        uint8_t legal_arr[MAX_ACT_HEAD_DIM];
        float br_ent[MAX_ACT_BRANCHES];
        float br_ref_kl[MAX_ACT_BRANCHES];
        float new_lp = 0.0f;
        float ent = 0.0f;
        float total_ref_kl = 0.0f;

        uint off = 0u;
        for (uint br = 0u; br < K; ++br) {
            uint bs = p.branch_sizes[br];
            bool any_legal = false;
            if (p.use_action_mask != 0u) {
                for (uint a = 0u; a < bs; ++a) {
                    if (mb_masks[base + off + a] != 0u) { any_legal = true; break; }
                }
            }
            bool apply_mask = (p.use_action_mask != 0u) && any_legal;

            float max_l = -1e30f;
            for (uint a = 0u; a < bs; ++a) {
                uint8_t lg = (!apply_mask || mb_masks[base + off + a] != 0u) ? 1u : 0u;
                legal_arr[off + a] = lg;
                if (lg != 0u) {
                    float v = logits[base + off + a];
                    if (v > max_l) max_l = v;
                }
            }
            float sum_e = 0.0f;
            for (uint a = 0u; a < bs; ++a) {
                if (legal_arr[off + a] != 0u) sum_e += exp(logits[base + off + a] - max_l);
            }
            float lse = max_l + log(sum_e);

            float eb = 0.0f;
            for (uint a = 0u; a < bs; ++a) {
                if (legal_arr[off + a] != 0u) {
                    float lp = logits[base + off + a] - lse;
                    float pr = exp(lp);
                    logps[off + a] = lp;
                    probs[off + a] = pr;
                    eb -= pr * lp;
                } else {
                    logps[off + a] = 0.0f;
                    probs[off + a] = 0.0f;
                }
            }
            br_ent[br] = eb;
            ent += eb;
            new_lp += logps[off + (uint)act_i[br]];

            float kl_b = 0.0f;
            if (kl_c > 0.0f) {
                float rmax = -1e30f;
                for (uint a = 0u; a < bs; ++a) {
                    if (legal_arr[off + a] != 0u) rmax = max(rmax, ref_logits[base + off + a]);
                }
                float rsum = 0.0f;
                for (uint a = 0u; a < bs; ++a) {
                    if (legal_arr[off + a] != 0u) rsum += exp(ref_logits[base + off + a] - rmax);
                }
                float rlse = rmax + log(rsum);
                for (uint a = 0u; a < bs; ++a) {
                    if (legal_arr[off + a] != 0u) {
                        float rlp = ref_logits[base + off + a] - rlse;
                        ref_logps[off + a] = rlp;
                        kl_b += probs[off + a] * (logps[off + a] - rlp);
                    } else {
                        ref_logps[off + a] = 0.0f;
                    }
                }
                total_ref_kl += kl_b;
            }
            br_ref_kl[br] = kl_b;
            off += bs;
        }

        float log_ratio = new_lp - old_logprobs[i];
        float ratio = exp(clamp(log_ratio, -20.0f, 20.0f));
        float approx_kl = (ratio - 1.0f) - log_ratio;
        float clipfrac = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;

        float pg1 = -adv * ratio;
        bool pg_is_clipped = fabs(ratio - 1.0f) > clip_c;
        float pg2 = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
        float pg_loss = (pg_is_clipped && pg2 > pg1) ? pg2 : pg1;
        float g_logp  = (pg_is_clipped && pg2 > pg1) ? 0.0f : (-adv * ratio);

        off = 0u;
        for (uint br = 0u; br < K; ++br) {
            uint bs = p.branch_sizes[br];
            uint chosen = (uint)act_i[br];
            float eb = br_ent[br];
            float kl_b = br_ref_kl[br];
            for (uint a = 0u; a < bs; ++a) {
                if (legal_arr[off + a] != 0u) {
                    float ind = (a == chosen) ? 1.0f : 0.0f;
                    float dl = g_logp * (ind - probs[off + a]) + ent_c * probs[off + a] * (logps[off + a] + eb);
                    if (kl_c > 0.0f) {
                        dl += kl_c * probs[off + a] * ((logps[off + a] - ref_logps[off + a]) - kl_b);
                    }
                    d_out_f32[off + a] = dl;
                } else {
                    d_out_f32[off + a] = 0.0f;
                }
            }
            off += bs;
        }
        *out_pg = pg_loss + kl_c * total_ref_kl;
        *out_ent = ent; *out_kl = approx_kl; *out_cf = clipfrac;
    }

    // Clipped Value Loss (Raw or Symlog Space)
    float val   = values[i];
    float old_v = (p.use_symlog != 0u) ? mp_symlog(old_values[i]) : old_values[i];
    float ret   = (p.use_symlog != 0u) ? mp_symlog(returns[i])    : returns[i];
    float v_diff = val - ret;
    float v_loss_unclipped = v_diff * v_diff;
    bool v_is_clipped = fabs(val - old_v) > clip_c;
    float v_clipped = old_v + clamp(val - old_v, -clip_c, clip_c);
    float v_diff_clipped = v_clipped - ret;
    float v_loss_clipped = v_diff_clipped * v_diff_clipped;

    *out_vf    = 0.5f * ((v_is_clipped && v_loss_clipped > v_loss_unclipped) ? v_loss_clipped : v_loss_unclipped);
    *d_val_out = (v_is_clipped && v_loss_clipped > v_loss_unclipped) ? 0.0f : (vf_c * v_diff);
}

kernel void ppo_loss_grad_p1(
    device const float*         logits       [[buffer(0)]],
    device const float*         values       [[buffer(1)]],
    device const void*          actions      [[buffer(2)]],
    device const float*         old_logprobs [[buffer(3)]],
    device const float*         old_values   [[buffer(4)]],
    device const float*         advantages   [[buffer(5)]],
    device const float*         returns      [[buffer(6)]],
    device const PpoMetricsBuf* metrics      [[buffer(7)]],
    device float*               d_logits     [[buffer(8)]],
    device float*               d_values     [[buffer(9)]],
    device float*               partial_m    [[buffer(10)]], // [128 * 21]
    device const float*         log_std      [[buffer(11)]],
    constant PpoLossParams&     p            [[buffer(12)]],
    device const uint8_t*       mb_masks     [[buffer(13)]],
    device const float*         ref_logits   [[buffer(14)]],
    device const float*         ref_log_std  [[buffer(15)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint num_groups [[threadgroups_per_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_m[5][256];
    threadgroup float s_dls[256];

    float acc_pg = 0.0f, acc_vf = 0.0f, acc_ent = 0.0f, acc_kl = 0.0f, acc_cf = 0.0f;
    float acc_dls[MAX_CONT_DIM];
    for (uint d = 0u; d < MAX_CONT_DIM; ++d) acc_dls[d] = 0.0f;

    uint N = p.N, O = p.actor_out_dim;
    float gscale = p.grad_scale;
    float adv_mean = metrics->adv_mean;
    float adv_inv_std = metrics->adv_inv_std;

    uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < N; i += stride) {
        float d_head[MAX_ACT_HEAD_DIM];
        float dv, pg, vf, ent, kl, cf;
        ppo_sample_eval(logits, values, actions, old_logprobs, old_values, advantages, returns, log_std, mb_masks,
                        ref_logits, ref_log_std, adv_mean, adv_inv_std, i, p,
                        d_head, &dv, acc_dls, &pg, &vf, &ent, &kl, &cf);
        for (uint o = 0u; o < O; ++o) d_logits[i * O + o] = d_head[o] * gscale;
        d_values[i] = dv * gscale;
        acc_pg += pg; acc_vf += vf; acc_ent += ent; acc_kl += kl; acc_cf += cf;
    }

    s_m[0][lid] = acc_pg; s_m[1][lid] = acc_vf; s_m[2][lid] = acc_ent; s_m[3][lid] = acc_kl; s_m[4][lid] = acc_cf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            for (uint k = 0u; k < 5u; ++k) s_m[k][lid] += s_m[k][lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        for (uint k = 0u; k < 5u; ++k) partial_m[gid * 21u + k] = s_m[k][0];
    }

    if (mp_is_continuous(p.action_type)) {
        uint D = p.action_branches;
        for (uint d = 0u; d < D; ++d) {
            s_dls[lid] = acc_dls[d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (lid < s) s_dls[lid] += s_dls[lid + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (lid == 0u) partial_m[gid * 21u + 5u + d] = s_dls[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void ppo_loss_grad_p1_f16(
    device const float*         logits       [[buffer(0)]],
    device const float*         values       [[buffer(1)]],
    device const void*          actions      [[buffer(2)]],
    device const float*         old_logprobs [[buffer(3)]],
    device const float*         old_values   [[buffer(4)]],
    device const float*         advantages   [[buffer(5)]],
    device const float*         returns      [[buffer(6)]],
    device const PpoMetricsBuf* metrics      [[buffer(7)]],
    device half*                d_logits_f16 [[buffer(8)]],
    device half*                d_values_f16 [[buffer(9)]],
    device float*               partial_m    [[buffer(10)]], // [128 * 21]
    device const float*         log_std      [[buffer(11)]],
    constant PpoLossParams&     p            [[buffer(12)]],
    device const uint8_t*       mb_masks     [[buffer(13)]],
    device const float*         ref_logits   [[buffer(14)]],
    device const float*         ref_log_std  [[buffer(15)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint num_groups [[threadgroups_per_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_m[5][256];
    threadgroup float s_dls[256];

    float acc_pg = 0.0f, acc_vf = 0.0f, acc_ent = 0.0f, acc_kl = 0.0f, acc_cf = 0.0f;
    float acc_dls[MAX_CONT_DIM];
    for (uint d = 0u; d < MAX_CONT_DIM; ++d) acc_dls[d] = 0.0f;

    uint N = p.N, O = p.actor_out_dim, O_pad = p.actor_out_pad;
    float gscale = p.grad_scale;
    float adv_mean = metrics->adv_mean;
    float adv_inv_std = metrics->adv_inv_std;

    uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < N; i += stride) {
        float d_head[MAX_ACT_HEAD_DIM];
        float dv, pg, vf, ent, kl, cf;
        ppo_sample_eval(logits, values, actions, old_logprobs, old_values, advantages, returns, log_std, mb_masks,
                        ref_logits, ref_log_std, adv_mean, adv_inv_std, i, p,
                        d_head, &dv, acc_dls, &pg, &vf, &ent, &kl, &cf);
        uint out_base = i * O_pad;
        for (uint o = 0u; o < O; ++o)     d_logits_f16[out_base + o] = half(d_head[o] * gscale);
        for (uint o = O; o < O_pad; ++o)  d_logits_f16[out_base + o] = half(0.0h);
        d_values_f16[i * 2u]      = half(dv * gscale);
        d_values_f16[i * 2u + 1u] = half(0.0h);
        acc_pg += pg; acc_vf += vf; acc_ent += ent; acc_kl += kl; acc_cf += cf;
    }

    s_m[0][lid] = acc_pg; s_m[1][lid] = acc_vf; s_m[2][lid] = acc_ent; s_m[3][lid] = acc_kl; s_m[4][lid] = acc_cf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            for (uint k = 0u; k < 5u; ++k) s_m[k][lid] += s_m[k][lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        for (uint k = 0u; k < 5u; ++k) partial_m[gid * 21u + k] = s_m[k][0];
    }

    if (mp_is_continuous(p.action_type)) {
        uint D = p.action_branches;
        for (uint d = 0u; d < D; ++d) {
            s_dls[lid] = acc_dls[d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (lid < s) s_dls[lid] += s_dls[lid + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (lid == 0u) partial_m[gid * 21u + 5u + d] = s_dls[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// Behavior Cloning Loss + Exact Analytical Gradients (FP32 & FP16)
// ============================================================================
static inline void bc_sample_eval(
    device const float*     logits,
    device const void*      actions_raw,
    device const float*     log_std_buf,
    device const uint8_t*   mb_masks,
    uint                    i,
    constant PpoLossParams& p,
    thread float*           d_out_f32,
    thread float*           acc_dls,
    thread float*           out_nll,
    thread float*           out_ent,
    thread float*           out_acc
) {
    uint O = p.actor_out_dim;
    uint base = i * O;
    float ent_c = p.ent_coef;

    if (mp_is_continuous(p.action_type)) {
        uint D = p.action_branches;
        bool squashed = (p.action_type == ACT_CONTINUOUS_TANH);
        device const float* act_f = (device const float*)actions_raw + i * D;
        const float half_log_2pi = 0.9189385332f;
        float nll = 0.0f, ent = 0.0f, mse = 0.0f;
        for (uint d = 0u; d < D; ++d) {
            float mu = logits[base + d];
            float raw_ls = log_std_buf[d];
            float ls = clamp(raw_ls, -4.0f, 1.5f);
            float inv_s = exp(-ls);
            float raw_a = act_f[d];
            float log_det = 0.0f;
            if (squashed) {
                float ac = clamp(raw_a, -0.99991f, 0.99991f);
                raw_a = 0.5f * log((1.0f + ac) / (1.0f - ac));
                float ax = fabs(raw_a);
                log_det = 2.0f * (0.69314718056f - ax - log(1.0f + exp(-2.0f * ax)));
            }
            float u = (raw_a - mu) * inv_s;
            nll += 0.5f * u * u + ls + half_log_2pi + log_det;
            ent += ls + 0.5f + half_log_2pi;
            float pred_a = squashed ? tanh(mu) : mu;
            float diff_a = pred_a - act_f[d];
            mse += diff_a * diff_a;
            d_out_f32[d] = -u * inv_s;
            bool in_bounds = (raw_ls > -4.0f && raw_ls < 1.5f);
            acc_dls[d] += in_bounds ? (1.0f - u * u - ent_c) : 0.0f;
        }
        *out_nll = nll; *out_ent = ent; *out_acc = mse / (float)D;
    } else {
        uint K = p.action_branches;
        device const int32_t* act_i = (device const int32_t*)actions_raw + i * K;
        float nll = 0.0f, ent = 0.0f, match_cnt = 0.0f;
        uint off = 0u;
        for (uint br = 0u; br < K; ++br) {
            uint bs = p.branch_sizes[br];
            bool any_legal = false;
            if (p.use_action_mask != 0u) {
                for (uint a = 0u; a < bs; ++a) if (mb_masks[base + off + a] != 0u) { any_legal = true; break; }
            }
            bool apply_mask = (p.use_action_mask != 0u) && any_legal;

            float max_l = -1e30f;
            uint argmax = 0u;
            uint8_t lg_arr[MAX_ACT_HEAD_DIM];
            for (uint a = 0u; a < bs; ++a) {
                uint8_t lg = (!apply_mask || mb_masks[base + off + a] != 0u) ? 1u : 0u;
                lg_arr[a] = lg;
                if (lg != 0u) {
                    float v = logits[base + off + a];
                    if (v > max_l) { max_l = v; argmax = a; }
                }
            }
            float sum_e = 0.0f;
            for (uint a = 0u; a < bs; ++a) if (lg_arr[a] != 0u) sum_e += exp(logits[base + off + a] - max_l);
            float lse = max_l + log(sum_e);

            float eb = 0.0f;
            float prs[MAX_ACT_HEAD_DIM], lps[MAX_ACT_HEAD_DIM];
            for (uint a = 0u; a < bs; ++a) {
                if (lg_arr[a] != 0u) {
                    float lp = logits[base + off + a] - lse;
                    float pr = exp(lp);
                    lps[a] = lp; prs[a] = pr; eb -= pr * lp;
                } else {
                    lps[a] = 0.0f; prs[a] = 0.0f;
                }
            }
            uint chosen = (uint)act_i[br];
            nll -= lps[chosen];
            ent += eb;
            if (argmax == chosen) match_cnt += 1.0f;
            for (uint a = 0u; a < bs; ++a) {
                if (lg_arr[a] != 0u) {
                    float ind = (a == chosen) ? 1.0f : 0.0f;
                    d_out_f32[off + a] = (prs[a] - ind) + ent_c * prs[a] * (lps[a] + eb);
                } else {
                    d_out_f32[off + a] = 0.0f;
                }
            }
            off += bs;
        }
        *out_nll = nll; *out_ent = ent; *out_acc = match_cnt / (float)K;
    }
}

kernel void bc_loss_grad_p1(
    device const float*     logits    [[buffer(0)]],
    device const void*      actions   [[buffer(1)]],
    device float*           d_logits  [[buffer(2)]],
    device float*           d_values  [[buffer(3)]],
    device float*           partial_m [[buffer(4)]], // [128 * 21]
    device const float*     log_std   [[buffer(5)]],
    constant PpoLossParams& p         [[buffer(6)]],
    device const uint8_t*   mb_masks  [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint num_groups [[threadgroups_per_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_m[5][256];
    threadgroup float s_dls[256];
    float acc_nll = 0.0f, acc_ent = 0.0f, acc_acc = 0.0f;
    float acc_dls[MAX_CONT_DIM];
    for (uint d = 0u; d < MAX_CONT_DIM; ++d) acc_dls[d] = 0.0f;

    uint N = p.N, O = p.actor_out_dim;
    float gscale = p.grad_scale;
    uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < N; i += stride) {
        float d_head[MAX_ACT_HEAD_DIM];
        float nll, ent, acc;
        bc_sample_eval(logits, actions, log_std, mb_masks, i, p, d_head, acc_dls, &nll, &ent, &acc);
        for (uint o = 0u; o < O; ++o) d_logits[i * O + o] = d_head[o] * gscale;
        d_values[i] = 0.0f;
        acc_nll += nll; acc_ent += ent; acc_acc += acc;
    }
    s_m[0][lid] = acc_nll; s_m[1][lid] = 0.0f; s_m[2][lid] = acc_ent; s_m[3][lid] = 0.0f; s_m[4][lid] = acc_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) for (uint k = 0u; k < 5u; ++k) s_m[k][lid] += s_m[k][lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) for (uint k = 0u; k < 5u; ++k) partial_m[gid * 21u + k] = s_m[k][0];
    if (mp_is_continuous(p.action_type)) {
        uint D = p.action_branches;
        for (uint d = 0u; d < D; ++d) {
            s_dls[lid] = acc_dls[d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (lid < s) s_dls[lid] += s_dls[lid + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (lid == 0u) partial_m[gid * 21u + 5u + d] = s_dls[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void bc_loss_grad_p1_f16(
    device const float*     logits       [[buffer(0)]],
    device const void*      actions      [[buffer(1)]],
    device half*            d_logits_f16 [[buffer(2)]],
    device half*            d_values_f16 [[buffer(3)]],
    device float*           partial_m    [[buffer(4)]], // [128 * 21]
    device const float*     log_std      [[buffer(5)]],
    constant PpoLossParams& p            [[buffer(6)]],
    device const uint8_t*   mb_masks     [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint num_groups [[threadgroups_per_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_m[5][256];
    threadgroup float s_dls[256];
    float acc_nll = 0.0f, acc_ent = 0.0f, acc_acc = 0.0f;
    float acc_dls[MAX_CONT_DIM];
    for (uint d = 0u; d < MAX_CONT_DIM; ++d) acc_dls[d] = 0.0f;

    uint N = p.N, O = p.actor_out_dim, O_pad = p.actor_out_pad;
    float gscale = p.grad_scale;
    uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < N; i += stride) {
        float d_head[MAX_ACT_HEAD_DIM];
        float nll, ent, acc;
        bc_sample_eval(logits, actions, log_std, mb_masks, i, p, d_head, acc_dls, &nll, &ent, &acc);
        uint out_base = i * O_pad;
        for (uint o = 0u; o < O; ++o)    d_logits_f16[out_base + o] = half(d_head[o] * gscale);
        for (uint o = O; o < O_pad; ++o) d_logits_f16[out_base + o] = half(0.0h);
        d_values_f16[i * 2u]      = half(0.0h);
        d_values_f16[i * 2u + 1u] = half(0.0h);
        acc_nll += nll; acc_ent += ent; acc_acc += acc;
    }
    s_m[0][lid] = acc_nll; s_m[1][lid] = 0.0f; s_m[2][lid] = acc_ent; s_m[3][lid] = 0.0f; s_m[4][lid] = acc_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) for (uint k = 0u; k < 5u; ++k) s_m[k][lid] += s_m[k][lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) for (uint k = 0u; k < 5u; ++k) partial_m[gid * 21u + k] = s_m[k][0];
    if (mp_is_continuous(p.action_type)) {
        uint D = p.action_branches;
        for (uint d = 0u; d < D; ++d) {
            s_dls[lid] = acc_dls[d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (lid < s) s_dls[lid] += s_dls[lid + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (lid == 0u) partial_m[gid * 21u + 5u + d] = s_dls[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void ppo_loss_metrics_finalize(
    device const float*     partial_m [[buffer(0)]], // [128 * 21]
    device PpoMetricsBuf*   metrics   [[buffer(1)]],
    device float*           d_log_std [[buffer(2)]],
    constant PpoLossParams& p         [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float s_m[5][128];
    threadgroup float s_dls[128];

    for (uint k = 0u; k < 5u; ++k) s_m[k][lid] = partial_m[lid * 21u + k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (lid < s) {
            for (uint k = 0u; k < 5u; ++k) s_m[k][lid] += s_m[k][lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_N = 1.0f / (float)p.N;
    if (lid == 0u) {
        metrics->pg_loss   = s_m[0][0] * inv_N;
        metrics->vf_loss   = s_m[1][0] * inv_N;
        metrics->ent_loss  = s_m[2][0] * inv_N;
        metrics->approx_kl = s_m[3][0] * inv_N;
        metrics->clipfrac  = s_m[4][0] * inv_N;
    }

    if (mp_is_continuous(p.action_type) && d_log_std) {
        uint D = p.action_branches;
        for (uint d = 0u; d < D; ++d) {
            s_dls[lid] = partial_m[lid * 21u + 5u + d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 64u; s > 0u; s >>= 1u) {
                if (lid < s) s_dls[lid] += s_dls[lid + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (lid == 0u) d_log_std[d] = s_dls[0] * inv_N;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// Global L2 Gradient Norm Reduction + Single-Kernel Fused Clip & AdamW
// ============================================================================
kernel void grad_norm_sq_p1(
    device const float*   grads        [[buffer(0)]],
    device float*         partial_norm [[buffer(1)]],
    constant AdamWParams& p            [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint num_groups [[threadgroups_per_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float sdata[256];
    float sum = 0.0f;
    uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < p.total_params; i += stride) {
        float g = grads[i];
        sum += g * g;
    }
    sdata[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) partial_norm[gid] = sdata[0];
}

kernel void adamw_fused_clip_step(
    device float*         weights      [[buffer(0)]],
    device float*         grads        [[buffer(1)]],
    device float*         opt_m        [[buffer(2)]],
    device float*         opt_v        [[buffer(3)]],
    device const float*   partial_norm [[buffer(4)]],
    device PpoMetricsBuf* metrics      [[buffer(5)]],
    constant AdamWParams& p            [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float snorm[128];
    if (lid < 128u) snorm[lid] = partial_norm[lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (lid < s) snorm[lid] += snorm[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float grad_norm = sqrt(snorm[0]);
    float clip_scale = (grad_norm > p.max_grad_norm) ? (p.max_grad_norm / (grad_norm + 1e-6f)) : 1.0f;
    if (gid == 0u && lid == 0u && metrics) metrics->grad_norm = grad_norm;

    uint idx = gid * tg_size + lid;
    if (idx >= p.total_params) return;

    float g = grads[idx] * clip_scale;
    float m = p.beta1 * opt_m[idx] + (1.0f - p.beta1) * g;
    float v = p.beta2 * opt_v[idx] + (1.0f - p.beta2) * g * g;
    opt_m[idx] = m;
    opt_v[idx] = v;

    float w = weights[idx];
    w = w * (1.0f - p.lr * p.weight_decay) - p.lr * (m * p.bc1_inv) / (sqrt(v * p.bc2_inv) + p.eps);
    weights[idx] = w;
    grads[idx] = 0.0f;
}

kernel void adamw_fused_clip_step_f16(
    device float*         weights      [[buffer(0)]],
    device half*          weights_f16  [[buffer(1)]],
    device float*         grads        [[buffer(2)]],
    device float*         opt_m        [[buffer(3)]],
    device float*         opt_v        [[buffer(4)]],
    device const float*   partial_norm [[buffer(5)]],
    device PpoMetricsBuf* metrics      [[buffer(6)]],
    constant AdamWParams& p            [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float snorm[128];
    if (lid < 128u) snorm[lid] = partial_norm[lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (lid < s) snorm[lid] += snorm[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float grad_norm = sqrt(snorm[0]);
    float clip_scale = (grad_norm > p.max_grad_norm) ? (p.max_grad_norm / (grad_norm + 1e-6f)) : 1.0f;
    if (gid == 0u && lid == 0u && metrics) metrics->grad_norm = grad_norm;

    uint idx = gid * tg_size + lid;
    if (idx >= p.total_params) return;

    float g = grads[idx] * clip_scale;
    float m = p.beta1 * opt_m[idx] + (1.0f - p.beta1) * g;
    float v = p.beta2 * opt_v[idx] + (1.0f - p.beta2) * g * g;
    opt_m[idx] = m;
    opt_v[idx] = v;

    float w = weights[idx];
    w = w * (1.0f - p.lr * p.weight_decay) - p.lr * (m * p.bc1_inv) / (sqrt(v * p.bc2_inv) + p.eps);
    weights[idx] = w;
    weights_f16[idx] = half(w);
    grads[idx] = 0.0f;
}
