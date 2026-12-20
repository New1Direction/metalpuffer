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

// --clamp-rewards: gae_compute with each reward read clamped to [-1, 1], as PufferLib trains. The reward buffer is
// only read, so episode returns and logs stay raw. It is a kernel of its own, not a branch in gae_compute: under fast
// math a branch there changes how the default path's sum is compiled, and with it the default path's weights.
kernel void gae_compute_clamped(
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
    float gae = 0.0f;

    for (int t = (int)T - 1; t >= 0; --t) {
        uint idx = (uint)t * B + b;
        float next_val = (t == (int)T - 1) ? last_value[b] : values[((uint)t + 1u) * B + b];
        float next_nonterm = 1.0f - dones[((uint)t + 1u) * B + b];
        float val = values[idx];
        float delta = clamp(rewards[idx], -1.0f, 1.0f) + p.gamma * next_val * next_nonterm - val;
        gae = delta + p.gamma * p.gae_lambda * next_nonterm * gae;
        advantages[idx] = gae;
        returns[idx] = gae + val;
    }
}

// --gae-recompute: one minibatch's advantages and returns from the values its own training forward just gave, as
// PufferLib's puff_advantage does, so each update's targets follow the current network at no extra forward pass.
// A minibatch holds whole env columns: column mb is env perm[mb_offset + mb] of the rollout, whose rewards and dones
// are read in place. `values`, `adv` and `ret` are [T, MB]. The last step of the horizon has no successor inside
// the minibatch: PufferLib gives it advantage 0 and return = value, and so does this.
kernel void gae_minibatch(
    device const float*    rewards [[buffer(0)]],
    device const float*    dones   [[buffer(1)]],
    device const uint32_t* perm    [[buffer(2)]],
    device const float*    values  [[buffer(3)]],
    device float*          adv     [[buffer(4)]],
    device float*          ret     [[buffer(5)]],
    constant GaeMbParams&  p       [[buffer(6)]],
    uint mb [[thread_position_in_grid]]
) {
    if (mb >= p.MB) return;
    const bool clamp_r  = (p.clamp_rewards & 1u) != 0u;
    const bool roll_val = (p.clamp_rewards & 2u) != 0u;
    uint src_b = (p.contiguous != 0u) ? mb : perm[p.mb_offset + mb];
    uint last = (p.T - 1u) * p.MB + mb;
    uint last_v = roll_val ? ((p.T - 1u) * p.B_total + src_b) : last;
    adv[last] = 0.0f;
    ret[last] = values[last_v];

    float gae = 0.0f;
    for (int t = (int)p.T - 2; t >= 0; --t) {
        uint i = (uint)t * p.MB + mb;
        uint src = (uint)t * p.B_total + src_b;
        float r = clamp_r ? clamp(rewards[src], -1.0f, 1.0f) : rewards[src];
        float next_nonterm = 1.0f - dones[src + p.B_total];
        float val      = values[roll_val ? src : i];
        float next_val = values[roll_val ? (src + p.B_total) : (i + p.MB)];
        float delta = r + p.gamma * next_val * next_nonterm - val;
        gae = delta + p.gamma * p.gae_lambda * next_nonterm * gae;
        adv[i] = gae;
        ret[i] = gae + val;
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
    if (p.skip_adv_ret == 0u) {
        adv_dst[tid] = adv_src[src_idx];
        ret_dst[tid] = ret_src[src_idx];
    }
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

kernel void adv_stats_perm_p1(
    device const float*      adv      [[buffer(0)]],
    device const uint32_t*   perm     [[buffer(1)]],
    device float*            partials [[buffer(2)]],
    constant FlashPpoParams& fp       [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint num_groups [[threadgroups_per_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_n[256], s_m[256], s_m2[256];
    WelfordTriplet w = {0.0f, 0.0f, 0.0f};
    uint N = fp.T * fp.MB;
    uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < N; i += stride) {
        uint src_idx = i;
        if (fp.contiguous == 0u) {
            uint t  = i / fp.MB;
            uint mb = i - t * fp.MB;
            src_idx = t * fp.B_total + perm[fp.mb_offset + mb];
        }
        float x = adv[src_idx];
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
    float v_clip_c = (p.vf_clip_coef > 0.0f) ? p.vf_clip_coef : clip_c;
    bool v_is_clipped = fabs(val - old_v) > v_clip_c;
    float v_clipped = old_v + clamp(val - old_v, -v_clip_c, v_clip_c);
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
    float adv_mean = (p.normalize_adv != 0u) ? metrics->adv_mean : 0.0f;
    float adv_inv_std = (p.normalize_adv != 0u) ? metrics->adv_inv_std : 1.0f;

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

// Per-sample FP16 gradient guard: un-normalized per-sample policy gradients scale with 1/sigma and can
// exceed half's 65504 range once a continuous policy's std collapses (observed on gpu_walker2d).
// Global L2 clipping already rescales such outliers, so clamping to +-1024 only prevents inf/NaN.
static inline half mp_gh(float x) { return half(clamp(x, -1024.0f, 1024.0f)); }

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
    float adv_mean = (p.normalize_adv != 0u) ? metrics->adv_mean : 0.0f;
    float adv_inv_std = (p.normalize_adv != 0u) ? metrics->adv_inv_std : 1.0f;

    uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < N; i += stride) {
        float d_head[MAX_ACT_HEAD_DIM];
        float dv, pg, vf, ent, kl, cf;
        ppo_sample_eval(logits, values, actions, old_logprobs, old_values, advantages, returns, log_std, mb_masks,
                        ref_logits, ref_log_std, adv_mean, adv_inv_std, i, p,
                        d_head, &dv, acc_dls, &pg, &vf, &ent, &kl, &cf);
        uint out_base = i * O_pad;
        for (uint o = 0u; o < O; ++o)     d_logits_f16[out_base + o] = mp_gh(d_head[o] * gscale);
        for (uint o = O; o < O_pad; ++o)  d_logits_f16[out_base + o] = half(0.0h);
        d_values_f16[i * 2u]      = mp_gh(dv * gscale);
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
        for (uint o = 0u; o < O; ++o)    d_logits_f16[out_base + o] = mp_gh(d_head[o] * gscale);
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

kernel void adamw_fused_clip_step_f16_trans(
    device float*              weights      [[buffer(0)]],
    device half*               weights_f16  [[buffer(1)]],
    device float*              grads        [[buffer(2)]],
    device float*              opt_m        [[buffer(3)]],
    device float*              opt_v        [[buffer(4)]],
    device const float*        partial_norm [[buffer(5)]],
    device PpoMetricsBuf*      metrics      [[buffer(6)]],
    constant AdamWParams&      p            [[buffer(7)]],
    constant FlashTransParams& tp           [[buffer(8)]],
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
    const half hw = half(w);
    weights[idx] = w;
    weights_f16[idx] = hw;
    grads[idx] = 0.0f;

    const uint enc_end = tp.w_enc_off + 64u * tp.enc_cols;
    if (idx >= tp.w_enc_off && idx < enc_end) {
        const uint rel = idx - tp.w_enc_off;
        const uint r   = rel / tp.enc_cols;
        const uint c   = rel - r * tp.enc_cols;
        weights_f16[tp.w_enc_t_off + c * 64u + r] = hw;
    } else if (idx >= tp.w_blk_off && idx < tp.w_blk_off + 4096u) {
        const uint rel = idx - tp.w_blk_off;
        weights_f16[tp.w_blk_t_off + (rel & 63u) * 64u + (rel >> 6)] = hw;
    }
}

// ============================================================================
// "FlashPPO" SRAM-Fused Training Mega-Kernel (H=64, L=1, obs_dim_pad<=64, O<=12)
// Runs Gather(perm) + inline obs_rms + Forward(Enc+Blk0+Heads) + PPO Clipped Loss
// + Backward(Heads+Blk0+Enc dX & register-pinned dW/db) strictly inside 28 KB
// threadgroup SRAM with ZERO intermediate activation/gradient DRAM traffic!
// ============================================================================
static inline float4 flash_sigmoid4(float4 x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline uint flash_map_idx(uint idx, device const uint32_t* perm, constant FlashPpoParams& fp) {
    if (fp.contiguous != 0u) return idx;
    uint t  = idx / fp.MB;
    uint mb = idx - t * fp.MB;
    return t * fp.B_total + perm[fp.mb_offset + mb];
}

static inline half4 flash_load_obs4(
    device const half*       obs,
    device const uint32_t*   perm,
    device const float*      rms_mean,
    device const float*      rms_inv_std,
    uint row, uint gc, uint N, constant FlashPpoParams& fp
) {
    if (row >= N || gc >= fp.obs_dim_pad) return half4(0.0h);
    uint src_row = flash_map_idx(row, perm, fp);
    half4 raw = *(device const half4*)(obs + (size_t)src_row * fp.obs_dim_pad + gc);
    if (fp.use_obs_rms == 0u) return raw;
    float4 v = float4(raw);
    float4 out = float4(0.0f);
    if (gc + 0u < fp.obs_dim) out.x = clamp((v.x - rms_mean[gc + 0u]) * rms_inv_std[gc + 0u], -10.0f, 10.0f);
    if (gc + 1u < fp.obs_dim) out.y = clamp((v.y - rms_mean[gc + 1u]) * rms_inv_std[gc + 1u], -10.0f, 10.0f);
    if (gc + 2u < fp.obs_dim) out.z = clamp((v.z - rms_mean[gc + 2u]) * rms_inv_std[gc + 2u], -10.0f, 10.0f);
    if (gc + 3u < fp.obs_dim) out.w = clamp((v.w - rms_mean[gc + 3u]) * rms_inv_std[gc + 3u], -10.0f, 10.0f);
    return half4(out);
}

static inline float2 flash_sigmoid2(float2 x) {
    return 1.0f / (1.0f + exp(-x));
}

// Optional specialization of flash_ppo_train_h64_f16 to a run's fixed shape. The trainer sets these function
// constants (indices and flag bits in common.h), so the compiler unrolls the obs and action loops, turns the
// minibatch divide into a multiply and drops branches the run never takes. Unset, as in the generic pipeline,
// every value comes from the params structs.
constant uint FLASH_K_OBS_FC      [[function_constant(FLASH_FC_K_OBS)]];
constant uint FLASH_O_FC          [[function_constant(FLASH_FC_O)]];
constant uint FLASH_MB_FC         [[function_constant(FLASH_FC_MB)]];
constant uint FLASH_FLAGS_FC      [[function_constant(FLASH_FC_FLAGS)]];
constant uint FLASH_LOOP_DEPTH_FC [[function_constant(FLASH_FC_LOOP_DEPTH)]];
constant bool FLASH_SPECIALIZED   = is_function_constant_defined(FLASH_K_OBS_FC);
constant bool FLASH_HAS_LOOP_FC   = is_function_constant_defined(FLASH_LOOP_DEPTH_FC);

static inline uint flash_map_idx_s(uint idx, device const uint32_t* perm, constant FlashPpoParams& fp, uint MB, bool contig) {
    if (contig) return idx;
    uint t = idx / MB;
    return t * fp.B_total + perm[fp.mb_offset + (idx - t * MB)];
}

static inline half4 flash_load_obs4_s(
    device const half*       obs,
    device const uint32_t*   perm,
    device const float*      rms_mean,
    device const float*      rms_inv_std,
    uint row, uint gc, uint N, constant FlashPpoParams& fp, uint K_obs, uint MB, bool contig, bool use_rms
) {
    if (row >= N || gc >= K_obs) return half4(0.0h);
    uint src_row = flash_map_idx_s(row, perm, fp, MB, contig);
    half4 raw = *(device const half4*)(obs + (size_t)src_row * K_obs + gc);
    if (!use_rms) return raw;
    float4 v = float4(raw);
    float4 out = float4(0.0f);
    if (gc + 0u < fp.obs_dim) out.x = clamp((v.x - rms_mean[gc + 0u]) * rms_inv_std[gc + 0u], -10.0f, 10.0f);
    if (gc + 1u < fp.obs_dim) out.y = clamp((v.y - rms_mean[gc + 1u]) * rms_inv_std[gc + 1u], -10.0f, 10.0f);
    if (gc + 2u < fp.obs_dim) out.z = clamp((v.z - rms_mean[gc + 2u]) * rms_inv_std[gc + 2u], -10.0f, 10.0f);
    if (gc + 3u < fp.obs_dim) out.w = clamp((v.w - rms_mean[gc + 3u]) * rms_inv_std[gc + 3u], -10.0f, 10.0f);
    return half4(out);
}

template <bool CompactLane>
static inline void flash_ppo_train_h64_body(
    device const half*          obs,
    device const void*          actions,
    device const float*         old_logprobs,
    device const float*         old_values,
    device const float*         advantages,
    device const float*         returns,
    device const uint8_t*       masks,
    device const uint32_t*      perm,
    device const half*          weights_f16,
    device const float*         weights_f32,
    device const float*         rms_mean,
    device const float*         rms_inv_std,
    device const PpoMetricsBuf* metrics,
    device float*               partials,
    constant FlashPpoParams&    fp,
    constant PpoLossParams&     pp,
    threadgroup half*           sWenc,
    threadgroup half*           sWblk,
    threadgroup half*           sU0,
    threadgroup half*           sU1,
    threadgroup half*           sWork,
    threadgroup half*           sDAct,
    threadgroup float*          sLog,
    uint tgid,
    uint sgid,
    uint lane,
    uint lid
) {
    uint N = pp.N;
    uint S = fp.num_slices;
    if (tgid >= S) return;

    uint total_tiles = (N + 31u) / 32u;
    uint tiles_per   = (total_tiles + S - 1u) / S;
    uint t_start     = tgid * tiles_per;
    uint t_end       = min(total_tiles, t_start + tiles_per);

    // 2x2 (16x16) 2D simdgroup blocking on [32, 64] for Fwd Stage 1, Fwd Stage 2, and Bwd Stage 4 dX_blk
    // (4 simdgroup_loads per 4 MMAs instead of 5 -> -20% SRAM matrix load instructions, -4 persistent VGPRs!).
    const uint fwd_m = sgid >> 2; // 0..1 -> 16 rows each for [32, 64]
    const uint fwd_n = sgid & 3u; // 0..3 -> 16 cols each for [32, 64]
    const uint sg_m  = sgid >> 1; // 0..3 -> 16 rows each for [64, 64] dW
    const uint sg_n  = sgid & 1u; // 0..1 -> 32 cols each for [64, 64] dW
    const uint hm    = sgid >> 2; // 0..1 -> 8 rows each for [16, 64] head dW
    const uint hn    = sgid & 3u; // 0..3 -> 16 cols each for [16, 64] head dW

    threadgroup float* sEp = (threadgroup float*)sWork; // 4096 B == 16 * 64 * 4

    // Register-pinned persistent gradient accumulators across ALL tiles in this slice!
    simdgroup_float8x8 acc_dW_blk[2][4];
    simdgroup_float8x8 acc_dW_enc[2][4];
    simdgroup_float8x8 acc_dW_head[2];
    for (uint i = 0u; i < 2u; ++i) {
        acc_dW_head[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint j = 0u; j < 4u; ++j) {
            acc_dW_blk[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_dW_enc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // Scalar-only bias & metric accumulators (ZERO thread-local arrays!)
    float4 acc_db_blk  = float4(0.0f);
    float2 acc_db_enc2[2] = {float2(0.0f), float2(0.0f)}; // [col block j=0..1] for 2x2 fwd_n*16 + j*8
    float  my_acc_db_loop = 0.0f; // (lid >> 6) = loop 0..3, (lid & 63) = col 0..63 when R_loop > 1
    float  my_acc_dg_loop = 0.0f;
    float  acc_db_head = 0.0f; // lid 0..11 -> b_act[lid], lid crt_row -> b_crt
    float  acc_dls_col = 0.0f; // lid 0..11 -> log_std[lid]
    float  acc_pg = 0.0f, acc_vf = 0.0f, acc_ent = 0.0f, acc_kl = 0.0f, acc_cf = 0.0f;

    device const half*  W_enc  = weights_f16 + fp.w_enc_off;
    device const float* b_enc  = weights_f32 + fp.b_enc_off;
    device const half*  W_blk  = weights_f16 + fp.w_blk_off;
    device const float* b_blk  = weights_f32 + fp.b_blk_off;
    device const half*  W_act  = weights_f16 + fp.w_act_off;
    device const float* b_act  = weights_f32 + fp.b_act_off;
    device const half*  W_crt  = weights_f16 + fp.w_crt_off;
    device const float* b_crt  = weights_f32 + fp.b_crt_off;
    device const float* log_s  = weights_f32 + fp.log_std_off;

    const float adv_mean    = (pp.normalize_adv != 0u) ? metrics->adv_mean    : 0.0f;
    const float adv_inv_std = (pp.normalize_adv != 0u) ? metrics->adv_inv_std : 1.0f;
    const uint  K_obs       = FLASH_SPECIALIZED ? FLASH_K_OBS_FC : fp.obs_dim_pad;
    const uint  O           = FLASH_SPECIALIZED ? FLASH_O_FC     : pp.actor_out_dim;
    const uint  MB          = FLASH_SPECIALIZED ? FLASH_MB_FC    : fp.MB;
    const uint  R_loop      = FLASH_HAS_LOOP_FC ? FLASH_LOOP_DEPTH_FC : max(1u, fp.loop_depth);
    // Single-branch discrete with at most 8 actions runs the loss on all 8 lanes of a sample (FLASH_SPEC_LANE_LOSS).
    const uint  spec_flags  = FLASH_SPECIALIZED ? FLASH_FLAGS_FC
        : ((fp.contiguous      != 0u ? FLASH_SPEC_CONTIGUOUS  : 0u) | (fp.use_obs_rms != 0u ? FLASH_SPEC_OBS_RMS : 0u) |
           (pp.use_symlog      != 0u ? FLASH_SPEC_SYMLOG      : 0u) |
           (pp.use_action_mask != 0u ? FLASH_SPEC_ACTION_MASK : 0u) |
           (fp.adv_contiguous  != 0u ? FLASH_SPEC_ADV_CONTIG  : 0u) |
           ((!mp_is_continuous(pp.action_type) && pp.action_branches == 1u && pp.actor_out_dim <= 8u)
                ? FLASH_SPEC_LANE_LOSS : 0u));
    const bool  contig      = (spec_flags & FLASH_SPEC_CONTIGUOUS)  != 0u;
    const bool  use_rms     = (spec_flags & FLASH_SPEC_OBS_RMS)     != 0u;
    const bool  use_symlog  = (spec_flags & FLASH_SPEC_SYMLOG)      != 0u;
    const bool  use_mask    = (spec_flags & FLASH_SPEC_ACTION_MASK) != 0u;
    const bool  adv_contig  = (spec_flags & FLASH_SPEC_ADV_CONTIG)  != 0u;
    const bool  lane_loss   = CompactLane ? true : ((spec_flags & FLASH_SPEC_LANE_LOSS) != 0u);
    device half* tg_loop_cache = (R_loop > 1u)
        ? ((device half*)(partials + (size_t)S * (fp.padded_params + 8u)) + (size_t)tgid * (MAX_LOOP_DEPTH * 4096u))
        : nullptr;
    const uint  er          = lid >> 4;  // 0..15
    const uint  fq          = lane >> 2;
    const uint  fr_r        = (fq & 4u) + ((lane >> 1) & 3u);         // this thread's row in an 8x8 fragment
    const uint  fr_c        = ((fq & 2u) << 1) + ((lane & 1u) << 1);  // its first of 2 adjacent columns
    const uint  ec4         = lid & 15u; // 0..15

    // Preload ENTIRE W_enc[64, K_obs] and W_blk[64, 64] into SRAM ONCE per TG!
    // In CompactLane (O < 8, K8 <= 40: Squared + Duel Arena), sLog (1536 B) and sDAct padding (768 B) are reclaimed
    // into sWenc[5888 halves], keeping BOTH sObs[32, K8] AND sH0[32, 64] live in SRAM up to K8 <= 40!
    // In generic mode, sWenc[4352 halves] keeps BOTH sObs and sH0 live up to K8 <= 24 (Continuous K_obs=20 -> K8=24!).
    const uint  K8        = (K_obs + 7u) & ~7u;
    const bool  obs_keep  = K8 <= 40u;
    const bool  h0_keep   = (R_loop == 1u) && (CompactLane ? (K8 <= 40u) : (K8 <= 24u));
    const bool  head_8    = CompactLane ? true : (O < 8u);
    const uint  crt_row   = head_8 ? O : 12u;
    const uint  da_stride = CompactLane ? 8u : 20u;
    // dW_enc column fragments: enc_f0 for sg_n 0 (columns 0 ..), enc_f1 for sg_n 1 (columns enc_c1 ..).
    const uint  enc_f0    = (K8 / 8u + 1u) / 2u;
    const uint  enc_f1    = K8 / 8u - enc_f0;
    const uint  enc_c1    = enc_f0 * 8u;
    const uint  we_stride = obs_keep ? K8 : 64u;  // also the obs tile's stride
    threadgroup half* sObs = obs_keep ? sWenc + 64u * K8 : sWork;
    threadgroup half* sH0  = h0_keep  ? sWenc + 96u * K8 : sWork;
    for (uint idx = lid; idx < 1024u; idx += 256u) {
        uint r  = idx >> 4;
        uint c4 = idx & 15u;
        uint gc = c4 * 4u;
        if (gc < we_stride)
            *(threadgroup half4*)(sWenc + r * we_stride + gc) =
                (gc < K_obs) ? *(device const half4*)(W_enc + (size_t)r * K_obs + gc) : half4(0.0h);
        *(threadgroup half4*)(sWblk + r * 64u + gc) =
            *(device const half4*)(W_blk + (size_t)r * 64u + gc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3 mapping: 32 samples × 8 threads/sample (8 cols/thread = 2 float4s!)
    const uint   e_head    = lid >> 3;         // 0..31
    const uint   sub_head  = lid & 7u;         // 0..7
    const uint   d0_head   = sub_head * 8u;    // 0, 8, ..., 56
    const ushort base_lane = (ushort)(lane & ~7u);

    // Preload W_crt slice once (8 halves = 2 float4s, constant across all tiles!)
    const float4 wc0 = float4(*(device const half4*)(W_crt + d0_head + 0u));
    const float4 wc1 = float4(*(device const half4*)(W_crt + d0_head + 4u));
    const float  bc0 = b_crt[0];

    // ========================================================================
    // Persistent Tile Loop: 32 samples/tile, W_enc & W_blk 100% SRAM-PINNED!
    // ========================================================================
    for (uint ti = t_start; ti < t_end; ++ti) {
        uint m0 = ti * 32u;

        // --------------------------------------------------------------------
        // STAGE 1: Encoder Forward -> u0/s0 in sU0, h0 = SiLU(u0) in sH0 (2x2 16x16 blocking)
        // --------------------------------------------------------------------
        {
            simdgroup_float8x8 acc[2][2];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint idx = lid; idx < 512u; idx += 256u) {
                uint r  = idx >> 4;
                uint c4 = idx & 15u;
                if (c4 * 4u < we_stride)
                    *(threadgroup half4*)(sObs + r * we_stride + c4 * 4u) =
                        flash_load_obs4_s(obs, perm, rms_mean, rms_inv_std, m0 + r, c4 * 4u, N, fp, K_obs, MB, contig, use_rms);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < K_obs; kk += 8u) {
                simdgroup_half8x8 af[2], bf[2];
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sObs + (fwd_m * 16u + i * 8u) * we_stride + kk, we_stride);
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_load(bf[j], sWenc + (fwd_n * 16u + j * 8u) * we_stride + kk, we_stride, 0, true);
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            if (!obs_keep) threadgroup_barrier(mem_flags::mem_threadgroup);  // h0 below overwrites the obs in sWork
            for (uint j = 0u; j < 2u; ++j) {
                const uint c  = fwd_n * 16u + j * 8u + fr_c;
                const float2 be = float2(b_enc[c], b_enc[c + 1u]);
                for (uint i = 0u; i < 2u; ++i) {
                    const uint off = (fwd_m * 16u + i * 8u + fr_r) * 64u + c;
                    float2 u0 = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + be;
                    float2 s0 = flash_sigmoid2(u0);
                    half2  h0 = half2(u0 * s0);
                    *(threadgroup half2*)(sU0 + off) = h0_keep ? half2(s0) : half2(u0);
                    *(threadgroup half2*)(sH0 + off) = h0;
                    if (R_loop > 1u) *(device half2*)(tg_loop_cache + off) = h0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // --------------------------------------------------------------------
        // STAGE 2: Block 0 Forward -> s1 = sigmoid(u1) in sU1 (R=1), or R-pass Looped Residual in sWork (2x2 16x16 blocking)
        // --------------------------------------------------------------------
        if (R_loop == 1u) {
            simdgroup_float8x8 acc[2][2];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[2];
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sH0 + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_load(bf[j], sWblk + (fwd_n * 16u + j * 8u) * 64u + kk, 64u, 0, true);
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            if (!h0_keep) threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0u; j < 2u; ++j) {
                const uint c  = fwd_n * 16u + j * 8u + fr_c;
                const float2 bb = float2(b_blk[c], b_blk[c + 1u]);
                for (uint i = 0u; i < 2u; ++i) {
                    const uint off = (fwd_m * 16u + i * 8u + fr_r) * 64u + c;
                    float2 u1 = float2(half2(reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bb));
                    float2 s1 = flash_sigmoid2(u1);
                    *(threadgroup half2*)(sU1   + off) = half2(s1);
                    *(threadgroup half2*)(sWork + off) = half2(u1 * s1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint r_idx = 0u; r_idx < R_loop; ++r_idx) {
                simdgroup_float8x8 acc[2][2];
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[2];
                    for (uint i = 0u; i < 2u; ++i)
                        simdgroup_load(af[i], sWork + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_load(bf[j], sWblk + (fwd_n * 16u + j * 8u) * 64u + kk, 64u, 0, true);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                device const float* br = (r_idx == 0u) ? b_blk : (weights_f32 + fp.b_loop_off + (r_idx - 1u) * 64u);
                device const float* gr = weights_f32 + fp.g_loop_off + r_idx * 64u;
                device half* cache_pre = tg_loop_cache + r_idx * 4096u + 2048u;
                device half* cache_hn  = tg_loop_cache + (r_idx + 1u) * 4096u;
                for (uint j = 0u; j < 2u; ++j) {
                    const uint   c  = fwd_n * 16u + j * 8u + fr_c;
                    const float2 bv = float2(br[c], br[c + 1u]);
                    const float2 gv = float2(gr[c], gr[c + 1u]);
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint off = (fwd_m * 16u + i * 8u + fr_r) * 64u + c;
                        half2  pre = half2(reinterpret_cast<thread float2&>(acc[i][j].thread_elements()));
                        *(device half2*)(cache_pre + off) = pre;
                        float2 u   = float2(pre) + bv;
                        float2 s   = flash_sigmoid2(u);
                        float2 hp  = float2(*(threadgroup const half2*)(sWork + off));
                        half2  hn  = half2(hp + gv * (u * s));
                        *(threadgroup half2*)(sWork + off) = hn;
                        if (r_idx + 1u < R_loop) *(device half2*)(cache_hn + off) = hn;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // --------------------------------------------------------------------
        // STAGE 3: Heads Fwd + Inline PPO Loss/Grad (ZERO arrays!) + dX*SiLU'(u1) + MMA dW_head
        // --------------------------------------------------------------------
        {
            uint b = m0 + e_head;
            float4 x0 = float4(0.0f), x1 = float4(0.0f);
            if (b < N) {
                threadgroup const half* xe = sWork + e_head * 64u + d0_head;
                x0 = float4(*(threadgroup const half4*)(xe + 0u));
                x1 = float4(*(threadgroup const half4*)(xe + 4u));
            }

            float acc_v = dot(x0, wc0) + dot(x1, wc1);
            acc_v += simd_shuffle_xor(acc_v, 1u);
            acc_v += simd_shuffle_xor(acc_v, 2u);
            acc_v += simd_shuffle_xor(acc_v, 4u);
            float val = acc_v + bc0;

            // lane_loss: the 8 lanes of a sample each own one action (lane a = action a) and run the loss
            // together. Other action spaces run it on lane 0 alone.
            threadgroup float* log_row = CompactLane ? nullptr : (sLog + e_head * 12u);
            float my_logit = 0.0f;
            for (uint a = 0u; a < O; ++a) {
                device const half* wa = W_act + (size_t)a * 64u + d0_head;
                float acc_a = dot(x0, float4(*(device const half4*)(wa + 0u)))
                            + dot(x1, float4(*(device const half4*)(wa + 4u)));
                acc_a += simd_shuffle_xor(acc_a, 1u);
                acc_a += simd_shuffle_xor(acc_a, 2u);
                acc_a += simd_shuffle_xor(acc_a, 4u);
                if (sub_head == a) my_logit = acc_a + b_act[a];
                if (!CompactLane && !lane_loss && sub_head == 0u) log_row[a] = acc_a + b_act[a];
            }

            float d_val = 0.0f;
            threadgroup half* da_row = sDAct + e_head * da_stride;
            if (lane_loss) {
                da_row[sub_head] = 0.0h;
                if (!head_8) da_row[sub_head + 8u] = 0.0h;
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else if (sub_head == 0u) {
                const uint z_end = head_8 ? 8u : 16u;
                for (uint a = 0u; a < z_end; ++a) da_row[a] = 0.0h;
            }

            if (lane_loss && b < N) {
                uint  src_i    = flash_map_idx_s(b, perm, fp, MB, contig);
                uint  adv_i    = adv_contig ? b : src_i;
                float clip_c   = pp.clip_coef;
                float v_clip_c = (pp.vf_clip_coef > 0.0f) ? pp.vf_clip_coef : clip_c;
                float adv      = (advantages[adv_i] - adv_mean) * adv_inv_std;
                uint  chosen = (uint)((device const int32_t*)actions)[src_i];
                bool  is_act = sub_head < O;
                bool  legal  = is_act;
                if (use_mask) {
                    // An all-illegal mask is ignored, as in the serial path.
                    bool  m_legal = is_act && masks[(size_t)src_i * O + sub_head] != 0u;
                    uint  any     = m_legal ? 1u : 0u;
                    any |= simd_shuffle_xor(any, 1u);
                    any |= simd_shuffle_xor(any, 2u);
                    any |= simd_shuffle_xor(any, 4u);
                    legal = (any != 0u) ? m_legal : is_act;
                }
                float mx = legal ? my_logit : -1e30f;
                mx = max(mx, simd_shuffle_xor(mx, 1u));
                mx = max(mx, simd_shuffle_xor(mx, 2u));
                mx = max(mx, simd_shuffle_xor(mx, 4u));
                float se = legal ? exp(my_logit - mx) : 0.0f;
                se += simd_shuffle_xor(se, 1u);
                se += simd_shuffle_xor(se, 2u);
                se += simd_shuffle_xor(se, 4u);
                float lp = my_logit - (mx + log(se));
                float pr = legal ? exp(lp) : 0.0f;
                float eb = legal ? -pr * lp : 0.0f;
                eb += simd_shuffle_xor(eb, 1u);
                eb += simd_shuffle_xor(eb, 2u);
                eb += simd_shuffle_xor(eb, 4u);
                // An illegal chosen action reads -1e30, as in the serial path.
                float new_lp    = simd_shuffle(legal ? lp : -1e30f, (ushort)(base_lane + chosen));
                float log_ratio = new_lp - old_logprobs[src_i];
                float ratio     = exp(clamp(log_ratio, -20.0f, 20.0f));
                float pg1       = -adv * ratio;
                bool  pg_clip   = fabs(ratio - 1.0f) > clip_c;
                float pg2       = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
                float g_logp    = (pg_clip && pg2 > pg1) ? 0.0f : (-adv * ratio);
                if (legal) {
                    float ind = (sub_head == chosen) ? 1.0f : 0.0f;
                    da_row[sub_head] = mp_gh(g_logp * (ind - pr) + pp.ent_coef * pr * (lp + eb));
                }

                float old_v  = use_symlog ? mp_symlog(old_values[src_i]) : old_values[src_i];
                float ret    = use_symlog ? mp_symlog(returns[adv_i])    : returns[adv_i];
                float v_diff = val - ret;
                float vl_u   = v_diff * v_diff;
                bool  v_clip = fabs(val - old_v) > v_clip_c;
                float vc_d   = (old_v + clamp(val - old_v, -v_clip_c, v_clip_c)) - ret;
                float vl_c   = vc_d * vc_d;
                d_val        = (v_clip && vl_c > vl_u) ? 0.0f : (pp.vf_coef * v_diff);
                if (sub_head == 0u) {
                    da_row[crt_row] = mp_gh(d_val);
                    acc_pg  += (pg_clip && pg2 > pg1) ? pg2 : pg1;
                    acc_vf  += 0.5f * ((v_clip && vl_c > vl_u) ? vl_c : vl_u);
                    acc_ent += eb;
                    acc_kl  += (ratio - 1.0f) - log_ratio;
                    acc_cf  += pg_clip ? 1.0f : 0.0f;
                }
            } else if (!CompactLane && !lane_loss && sub_head == 0u && b < N) {
                uint  src_i    = flash_map_idx_s(b, perm, fp, MB, contig);
                uint  adv_i    = adv_contig ? b : src_i;
                float clip_c   = pp.clip_coef;
                float v_clip_c = (pp.vf_clip_coef > 0.0f) ? pp.vf_clip_coef : clip_c;
                float vf_c     = pp.vf_coef;
                float ent_c    = pp.ent_coef;
                float adv      = (advantages[adv_i] - adv_mean) * adv_inv_std;

                float pg_l = 0.0f, ent_l = 0.0f, kl_l = 0.0f, cf_l = 0.0f;
                if (mp_is_continuous(pp.action_type)) {
                    uint D = pp.action_branches;
                    bool squashed = (pp.action_type == ACT_CONTINUOUS_TANH);
                    device const float* act_f = (device const float*)actions + (size_t)src_i * D;
                    const float half_log_2pi = 0.9189385332f;
                    float new_lp = 0.0f;
                    for (uint d = 0u; d < D; ++d) {
                        float mu = log_row[d];
                        float ls = clamp(log_s[d], -4.0f, 1.5f);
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
                        log_row[d] = u;
                        new_lp += -0.5f * u * u - ls - half_log_2pi - log_det;
                        ent_l  += ls + 0.5f + half_log_2pi;
                    }
                    float log_ratio = new_lp - old_logprobs[src_i];
                    float ratio = exp(clamp(log_ratio, -20.0f, 20.0f));
                    kl_l = (ratio - 1.0f) - log_ratio;
                    cf_l = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;
                    float pg1 = -adv * ratio;
                    bool pg_clip = fabs(ratio - 1.0f) > clip_c;
                    float pg2 = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
                    pg_l = (pg_clip && pg2 > pg1) ? pg2 : pg1;
                    float g_logp = (pg_clip && pg2 > pg1) ? 0.0f : (-adv * ratio);
                    for (uint d = 0u; d < D; ++d) {
                        float u = log_row[d];
                        float raw_ls = log_s[d];
                        float ls = clamp(raw_ls, -4.0f, 1.5f);
                        da_row[d] = mp_gh(g_logp * u * exp(-ls));
                        log_row[d] = (raw_ls > -4.0f && raw_ls < 1.5f) ? (g_logp * (u * u - 1.0f) - ent_c) : 0.0f;
                    }
                } else {
                    uint K_br = pp.action_branches;
                    device const int32_t* act_i = (device const int32_t*)actions + (size_t)src_i * K_br;
                    float new_lp = 0.0f;
                    uint off = 0u;
                    for (uint br = 0u; br < K_br; ++br) {
                        uint bs = pp.branch_sizes[br];
                        bool any_legal = false;
                        if (use_mask) {
                            for (uint a = 0u; a < bs; ++a)
                                if (masks[(size_t)src_i * O + off + a] != 0u) { any_legal = true; break; }
                        }
                        bool apply_m = (use_mask) && any_legal;
                        float max_l = -1e30f;
                        for (uint a = 0u; a < bs; ++a) {
                            if (!apply_m || masks[(size_t)src_i * O + off + a] != 0u) {
                                max_l = max(max_l, log_row[off + a]);
                            }
                        }
                        float sum_e = 0.0f;
                        for (uint a = 0u; a < bs; ++a) {
                            if (!apply_m || masks[(size_t)src_i * O + off + a] != 0u) {
                                sum_e += exp(log_row[off + a] - max_l);
                            }
                        }
                        float lse = max_l + log(sum_e);
                        float eb = 0.0f;
                        for (uint a = 0u; a < bs; ++a) {
                            if (!apply_m || masks[(size_t)src_i * O + off + a] != 0u) {
                                float lp = log_row[off + a] - lse;
                                log_row[off + a] = lp;
                                eb -= exp(lp) * lp;
                            } else {
                                log_row[off + a] = -1e30f;
                            }
                        }
                        ent_l += eb;
                        new_lp += log_row[off + (uint)act_i[br]];
                        off += bs;
                    }
                    float log_ratio = new_lp - old_logprobs[src_i];
                    float ratio = exp(clamp(log_ratio, -20.0f, 20.0f));
                    kl_l = (ratio - 1.0f) - log_ratio;
                    cf_l = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;
                    float pg1 = -adv * ratio;
                    bool pg_clip = fabs(ratio - 1.0f) > clip_c;
                    float pg2 = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
                    pg_l = (pg_clip && pg2 > pg1) ? pg2 : pg1;
                    float g_logp = (pg_clip && pg2 > pg1) ? 0.0f : (-adv * ratio);
                    off = 0u;
                    for (uint br = 0u; br < K_br; ++br) {
                        uint bs = pp.branch_sizes[br];
                        uint chosen = (uint)act_i[br];
                        float eb = 0.0f;
                        for (uint a = 0u; a < bs; ++a) {
                            float lp = log_row[off + a];
                            if (lp > -1e20f) eb -= exp(lp) * lp;
                        }
                        for (uint a = 0u; a < bs; ++a) {
                            float lp = log_row[off + a];
                            if (lp > -1e20f) {
                                float pr = exp(lp);
                                float ind = (a == chosen) ? 1.0f : 0.0f;
                                da_row[off + a] = mp_gh(g_logp * (ind - pr) + ent_c * pr * (lp + eb));
                            }
                        }
                        off += bs;
                    }
                }

                float old_v = use_symlog ? mp_symlog(old_values[src_i]) : old_values[src_i];
                float ret   = use_symlog ? mp_symlog(returns[adv_i])    : returns[adv_i];
                float v_diff = val - ret;
                float vl_u   = v_diff * v_diff;
                bool v_clip  = fabs(val - old_v) > v_clip_c;
                float vc_d   = (old_v + clamp(val - old_v, -v_clip_c, v_clip_c)) - ret;
                float vl_c   = vc_d * vc_d;
                float vf_l   = 0.5f * ((v_clip && vl_c > vl_u) ? vl_c : vl_u);
                d_val        = (v_clip && vl_c > vl_u) ? 0.0f : (vf_c * v_diff);
                da_row[crt_row] = mp_gh(d_val);

                acc_pg  += pg_l;
                acc_vf  += vf_l;
                acc_ent += ent_l;
                acc_kl  += kl_l;
                acc_cf  += cf_l;
            } else if (!CompactLane && sub_head == 0u && mp_is_continuous(pp.action_type)) {
                for (uint d = 0u; d < O; ++d) log_row[d] = 0.0f;
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
            float dv_b = simd_shuffle(d_val, base_lane);
            float4 dx0 = dv_b * wc0, dx1 = dv_b * wc1;
            for (uint a = 0u; a < O; ++a) {
                float dl_b = float(da_row[a]);
                device const half* wa = W_act + (size_t)a * 64u + d0_head;
                dx0 += dl_b * float4(*(device const half4*)(wa + 0u));
                dx1 += dl_b * float4(*(device const half4*)(wa + 4u));
            }

            threadgroup half* u1e = sU1 + e_head * 64u + d0_head;
            if (b < N) {
                if (R_loop == 1u) {
                    // Algebraic zero-SRAM sigmoid elimination: SiLU'(u1) = s1 + h1 * (1 - s1), with h1 already in x0, x1!
                    float4 s0 = float4(*(threadgroup const half4*)(u1e + 0u));
                    float4 s1 = float4(*(threadgroup const half4*)(u1e + 4u));
                    *(threadgroup half4*)(u1e + 0u) = half4(dx0 * (s0 + x0 * (1.0f - s0)));
                    *(threadgroup half4*)(u1e + 4u) = half4(dx1 * (s1 + x1 * (1.0f - s1)));
                } else {
                    *(threadgroup half4*)(u1e + 0u) = half4(dx0);
                    *(threadgroup half4*)(u1e + 4u) = half4(dx1);
                }
            } else {
                *(threadgroup half4*)(u1e + 0u) = half4(0.0h);
                *(threadgroup half4*)(u1e + 4u) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lid <= crt_row) {
                float s = 0.0f;
                for (uint e = 0u; e < 32u; ++e) s += float(sDAct[e * da_stride + lid]);
                acc_db_head += s;
            } else if (!CompactLane && mp_is_continuous(pp.action_type) && lid >= 16u && lid < 16u + pp.action_branches) {
                uint d = lid - 16u;
                float s = 0.0f;
                for (uint e = 0u; e < 32u; ++e) s += sLog[e * 12u + d];
                acc_dls_col += s;
            }

            if (head_8) {
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af, bf0;
                    simdgroup_load(af,  sDAct + kk * da_stride, da_stride, 0, true);
                    simdgroup_load(bf0, sWork + kk * 64u + sgid * 8u, 64u, 0, false);
                    simdgroup_multiply_accumulate(acc_dW_head[0], af, bf0, acc_dW_head[0]);
                }
            } else {
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af, bf0, bf1;
                    simdgroup_load(af,  sDAct + kk * da_stride + hm * 8u, da_stride, 0, true);
                    simdgroup_load(bf0, sWork + kk * 64u + hn * 16u + 0u, 64u, 0, false);
                    simdgroup_load(bf1, sWork + kk * 64u + hn * 16u + 8u, 64u, 0, false);
                    simdgroup_multiply_accumulate(acc_dW_head[0], af, bf0, acc_dW_head[0]);
                    simdgroup_multiply_accumulate(acc_dW_head[1], af, bf1, acc_dW_head[1]);
                }
            }
            if (!h0_keep) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // --------------------------------------------------------------------
        // STAGE 4: Blk0 Backward (ZERO W_blk loads — reads pinned sWblk & sH0!)
        // --------------------------------------------------------------------
        if (R_loop == 1u) {
            for (uint q = 0u; q < 2u; ++q) {
                uint off = (q * 16u + er) * 64u + ec4 * 4u;
                if (!h0_keep) {
                    float4 u0 = float4(*(threadgroup const half4*)(sU0 + off));
                    *(threadgroup half4*)(sWork + off) = half4(u0 * flash_sigmoid4(u0));
                }
                acc_db_blk += float4(*(threadgroup const half4*)(sU1 + off));
            }
            if (!h0_keep) threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sU1 + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sH0 + kk * 64u + (sg_n * 32u + j * 8u), 64u, 0, false);
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc_dW_blk[i][j], af[i], bf[j], acc_dW_blk[i][j]);
            }

            simdgroup_float8x8 acc_dx[2][2];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    acc_dx[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[2];
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sU1 + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_load(bf[j], sWblk + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(acc_dx[i][j], af[i], bf[j], acc_dx[i][j]);
            }
            for (uint j = 0u; j < 2u; ++j) {
                const uint c = fwd_n * 16u + j * 8u + fr_c;
                for (uint i = 0u; i < 2u; ++i) {
                    const uint r   = fwd_m * 16u + i * 8u + fr_r;
                    const uint off = r * 64u + c;
                    float2 du0 = float2(0.0f);
                    if (m0 + r < N) {
                        float2 dx = reinterpret_cast<thread float2&>(acc_dx[i][j].thread_elements());
                        if (h0_keep) {
                            float2 s0 = float2(*(threadgroup const half2*)(sU0 + off));
                            float2 h0 = float2(*(threadgroup const half2*)(sH0 + off));
                            du0 = dx * (s0 + h0 * (1.0f - s0));
                        } else {
                            float2 u0 = float2(*(threadgroup const half2*)(sU0 + off));
                            float2 s  = flash_sigmoid2(u0);
                            du0 = dx * s * (1.0f + u0 * (1.0f - s));
                        }
                    }
                    *(threadgroup half2*)(sU0 + off) = half2(du0);
                    acc_db_enc2[j] += du0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (int ri = int(R_loop) - 1; ri >= 0; --ri) {
                const uint r_idx = uint(ri);
                // Zero-recompute O(R) looped backward: read cached (h^{(r_idx)}, pre_u^{(r_idx)}) from L1/L2 tile slot!
                device const half*  cache_hr  = tg_loop_cache + r_idx * 4096u;
                device const half*  cache_pre = cache_hr + 2048u;
                device const float* br        = (r_idx == 0u) ? b_blk : (weights_f32 + fp.b_loop_off + (r_idx - 1u) * 64u);
                device const float* gr_w      = weights_f32 + fp.g_loop_off + r_idx * 64u;
                half2 dh_keep[2][2];
                half2 dg_keep[2][2];
                for (uint j = 0u; j < 2u; ++j) {
                    const uint   c  = fwd_n * 16u + j * 8u + fr_c;
                    const float2 bv = float2(br[c], br[c + 1u]);
                    const float2 gv = float2(gr_w[c], gr_w[c + 1u]);
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint row = fwd_m * 16u + i * 8u + fr_r;
                        const uint off = row * 64u + c;
                        *(threadgroup half2*)(sWork + off) = *(device const half2*)(cache_hr + off);
                        if (m0 + row < N) {
                            half2  dhh    = *(threadgroup const half2*)(sU1 + off);
                            float2 dh     = float2(dhh);
                            float2 ur     = float2(*(device const half2*)(cache_pre + off)) + bv;
                            float2 sr     = flash_sigmoid2(ur);
                            float2 silu_u = ur * sr;
                            float2 dsilu  = sr * (1.0f + ur * (1.0f - sr));
                            dh_keep[i][j] = dhh;
                            dg_keep[i][j] = half2(dh * silu_u);
                            *(threadgroup half2*)(sU1 + off) = half2(dh * gv * dsilu);
                        } else {
                            dh_keep[i][j] = half2(0.0h);
                            dg_keep[i][j] = half2(0.0h);
                            *(threadgroup half2*)(sU1 + off) = half2(0.0h);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if ((lid >> 6) == r_idx) {
                    uint col = lid & 63u;
                    float sb = 0.0f;
                    for (uint rw = 0u; rw < 32u; ++rw) sb += float(sU1[rw * 64u + col]);
                    my_acc_db_loop += sb;
                }

                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[4];
                    for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sU1   + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sWork + kk * 64u + (sg_n * 32u + j * 8u), 64u, 0, false);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc_dW_blk[i][j], af[i], bf[j], acc_dW_blk[i][j]);
                }

                simdgroup_float8x8 acc_dx[2][2];
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        acc_dx[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[2];
                    for (uint i = 0u; i < 2u; ++i)
                        simdgroup_load(af[i], sU1 + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_load(bf[j], sWblk + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_multiply_accumulate(acc_dx[i][j], af[i], bf[j], acc_dx[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint j = 0u; j < 2u; ++j) {
                    const uint c = fwd_n * 16u + j * 8u + fr_c;
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint row = fwd_m * 16u + i * 8u + fr_r;
                        const uint off = row * 64u + c;
                        *(threadgroup half2*)(sWork + off) = dg_keep[i][j];
                        float2 dh_prev = (m0 + row < N)
                            ? (float2(dh_keep[i][j]) + reinterpret_cast<thread float2&>(acc_dx[i][j].thread_elements()))
                            : float2(0.0f);
                        if (r_idx > 0u) {
                            *(threadgroup half2*)(sU1 + off) = half2(dh_prev);
                        } else {
                            float2 u0  = float2(*(threadgroup const half2*)(sU0 + off));
                            float2 s0  = flash_sigmoid2(u0);
                            float2 du0 = (m0 + row < N) ? (dh_prev * s0 * (1.0f + u0 * (1.0f - s0))) : float2(0.0f);
                            *(threadgroup half2*)(sU0 + off) = half2(du0);
                            acc_db_enc2[j] += du0;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if ((lid >> 6) == r_idx) {
                    uint col = lid & 63u;
                    float sg = 0.0f;
                    for (uint rw = 0u; rw < 32u; ++rw) sg += float(sWork[rw * 64u + col]);
                    my_acc_dg_loop += sg;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // --------------------------------------------------------------------
        // STAGE 5: Encoder dW_enc += sU0(d_u0)^T @ obs
        // --------------------------------------------------------------------
        {
            if (!obs_keep) {
                for (uint idx = lid; idx < 512u; idx += 256u) {
                    uint r  = idx >> 4;
                    uint c4 = idx & 15u;
                    *(threadgroup half4*)(sWork + r * 64u + c4 * 4u) =
                        flash_load_obs4_s(obs, perm, rms_mean, rms_inv_std, m0 + r, c4 * 4u, N, fp, K_obs, MB, contig, use_rms);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // The K8 / 8 column fragments that hold obs columns are split between the two halves (enc_f0 to
            // sg_n 0, the rest to sg_n 1, starting at column enc_c1); padding fragments are skipped. Under
            // specialization both counts are compile-time constants.
            if (sg_n == 0u) {
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[4];
                    for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sU0   + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                    for (uint j = 0u; j < enc_f0; ++j) simdgroup_load(bf[j], sObs + kk * we_stride + j * 8u, we_stride, 0, false);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < enc_f0; ++j)
                            simdgroup_multiply_accumulate(acc_dW_enc[i][j], af[i], bf[j], acc_dW_enc[i][j]);
                }
            } else if (enc_f1 != 0u) {
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[4];
                    for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sU0   + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                    for (uint j = 0u; j < enc_f1; ++j) simdgroup_load(bf[j], sObs + kk * we_stride + enc_c1 + j * 8u, we_stride, 0, false);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < enc_f1; ++j)
                            simdgroup_multiply_accumulate(acc_dW_enc[i][j], af[i], bf[j], acc_dW_enc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ========================================================================
    // FINAL SLICE FLUSH (ONCE per TG!): write flat partials[tgid, 0..padded_params+7]
    // ========================================================================
    const uint slice_stride = fp.padded_params + 8u;
    device float* pbase = partials + (size_t)tgid * slice_stride;
    for (uint idx = lid; idx < slice_stride; idx += 256u) pbase[idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Flush acc_dW_enc [64, K_obs]
    for (uint q = 0u; q < 4u; ++q) {
        if (sg_m == q) {
            if (sg_n == 0u) {
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < enc_f0; ++j)
                        simdgroup_store(acc_dW_enc[i][j], sEp + (i * 8u) * 64u + j * 8u, 64u);
            } else {
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < enc_f1; ++j)
                        simdgroup_store(acc_dW_enc[i][j], sEp + (i * 8u) * 64u + enc_c1 + j * 8u, 64u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gc = ec4 * 4u;
        if (gc < K_obs) {
            *(device float4*)(pbase + fp.w_enc_off + (size_t)(q * 16u + er) * K_obs + gc) =
                *(threadgroup float4*)(sEp + er * 64u + gc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Flush acc_dW_blk [64, 64]
    for (uint q = 0u; q < 4u; ++q) {
        if (sg_m == q) {
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc_dW_blk[i][j], sEp + (i * 8u) * 64u + (sg_n * 32u + j * 8u), 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(device float4*)(pbase + fp.w_blk_off + (size_t)(q * 16u + er) * 64u + ec4 * 4u) =
            *(threadgroup float4*)(sEp + er * 64u + ec4 * 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Flush acc_dW_head -> dW_actor [O, 64] + dW_critic [1, 64] (row crt_row)
    if (head_8) {
        simdgroup_store(acc_dW_head[0], sEp + sgid * 8u, 64u);
    } else {
        simdgroup_store(acc_dW_head[0], sEp + (hm * 8u) * 64u + hn * 16u + 0u, 64u);
        simdgroup_store(acc_dW_head[1], sEp + (hm * 8u) * 64u + hn * 16u + 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (er < O) {
        *(device float4*)(pbase + fp.w_act_off + (size_t)er * 64u + ec4 * 4u) =
            *(threadgroup float4*)(sEp + er * 64u + ec4 * 4u);
    } else if (er == crt_row) {
        *(device float4*)(pbase + fp.w_crt_off + ec4 * 4u) =
            *(threadgroup float4*)(sEp + crt_row * 64u + ec4 * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Reduce acc_db_enc2 [64] & acc_db_blk [64]
    for (uint j = 0u; j < 2u; ++j) {
        float2 v = acc_db_enc2[j];
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 16u);
        if (fr_r == 0u) *(threadgroup float2*)(sEp + fwd_m * 64u + fwd_n * 16u + j * 8u + fr_c) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 64u) {
        pbase[fp.b_enc_off + lid] = sEp[lid] + sEp[64u + lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (R_loop == 1u) {
        *(threadgroup float4*)(sEp + er * 64u + ec4 * 4u) = acc_db_blk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 64u) {
            float sum = 0.0f;
            for (uint r = 0u; r < 16u; ++r) sum += sEp[r * 64u + lid];
            pbase[fp.b_blk_off + lid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        uint r_own = lid >> 6;
        uint c_own = lid & 63u;
        if (r_own < R_loop) {
            if (r_own == 0u) pbase[fp.b_blk_off + c_own] = my_acc_db_loop;
            else             pbase[fp.b_loop_off + (r_own - 1u) * 64u + c_own] = my_acc_db_loop;
            pbase[fp.g_loop_off + r_own * 64u + c_own] = my_acc_dg_loop;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Write db_act, db_crt, d_log_std directly + reduce metrics[5] across 32 threads!
    if (lid < O) {
        pbase[fp.b_act_off + lid] = acc_db_head;
    } else if (lid == crt_row) {
        pbase[fp.b_crt_off] = acc_db_head;
    } else if (!CompactLane && mp_is_continuous(pp.action_type) && lid >= 16u && lid < 16u + pp.action_branches) {
        pbase[fp.log_std_off + (lid - 16u)] = acc_dls_col;
    }
    if (sub_head == 0u) {
        sEp[e_head * 8u + 0u] = acc_pg;
        sEp[e_head * 8u + 1u] = acc_vf;
        sEp[e_head * 8u + 2u] = acc_ent;
        sEp[e_head * 8u + 3u] = acc_kl;
        sEp[e_head * 8u + 4u] = acc_cf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 5u) {
        float sum = 0.0f;
        for (uint e = 0u; e < 32u; ++e) sum += sEp[e * 8u + lid];
        pbase[fp.padded_params + lid] = sum;
    }
}

// ============================================================================
// FlashPPO K <= 128 (puffer_breakout obs_dim=118 -> K=120!) + O(R) Zero-Recompute Looped Backward!
// - CompactLane=true,  PinWblk=false: 12,800 B <= 16,384 B SRAM -> FULL 2 TGs/core (160 simdgroups on M4)!
// - CompactLane=false, PinWblk=false: 15,104 B <= 16,384 B SRAM -> FULL 2 TGs/core (all discrete/continuous O<=12)!
// - CompactLane=true,  PinWblk=true:  20,992 B <= 32,768 B SRAM -> 1 TG/core with W_blk[64, 64] SRAM-pinned!
// ============================================================================
template <bool CompactLane, bool PinWblk>
static inline void flash_ppo_train_h64_k128_body(
    device const half*          obs,
    device const void*          actions,
    device const float*         old_logprobs,
    device const float*         old_values,
    device const float*         advantages,
    device const float*         returns,
    device const uint8_t*       masks,
    device const uint32_t*      perm,
    device const half*          weights_f16,
    device const float*         weights_f32,
    device const float*         rms_mean,
    device const float*         rms_inv_std,
    device const PpoMetricsBuf* metrics,
    device float*               partials,
    constant FlashPpoParams&    fp,
    constant PpoLossParams&     pp,
    threadgroup half*           sWblk,
    threadgroup half*           sBuf0,
    threadgroup half*           sBuf1,
    threadgroup half*           sBuf2,
    threadgroup half*           sDAct,
    threadgroup float*          sLog,
    uint tgid,
    uint sgid,
    uint lane,
    uint lid
) {
    const uint N = pp.N;
    const uint S = fp.num_slices;
    if (tgid >= S) return;

    const uint total_tiles = (N + 31u) / 32u;
    const uint tiles_per   = (total_tiles + S - 1u) / S;
    const uint t_start     = tgid * tiles_per;
    const uint t_end       = min(total_tiles, t_start + tiles_per);

    const uint fwd_m = sgid >> 2;
    const uint fwd_n = sgid & 3u;
    const uint sg_m  = sgid >> 1;
    const uint sg_n  = sgid & 1u;
    const uint hm    = sgid >> 2;
    const uint hn    = sgid & 3u;

    threadgroup float* sEp = (threadgroup float*)sBuf2;

    simdgroup_float8x8 acc_dW_blk[2][4];
    simdgroup_float8x8 acc_dW_enc0[2][4];
    simdgroup_float8x8 acc_dW_enc1[2][4];
    simdgroup_float8x8 acc_dW_head[2];
    for (uint i = 0u; i < 2u; ++i) {
        acc_dW_head[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint j = 0u; j < 4u; ++j) {
            acc_dW_blk[i][j]  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_dW_enc0[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_dW_enc1[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    float4 acc_db_blk     = float4(0.0f);
    float2 acc_db_enc2[2] = {float2(0.0f), float2(0.0f)};
    float  my_acc_db_loop = 0.0f;
    float  my_acc_dg_loop = 0.0f;
    float  acc_db_head    = 0.0f;
    float  acc_dls_col    = 0.0f;
    float  acc_pg = 0.0f, acc_vf = 0.0f, acc_ent = 0.0f, acc_kl = 0.0f, acc_cf = 0.0f;

    const bool          has_wt  = (fp.w_enc_t_off != 0u);
    device const half*  W_enc   = weights_f16 + fp.w_enc_off;
    device const half*  W_enc_T = weights_f16 + fp.w_enc_t_off;
    device const float* b_enc   = weights_f32 + fp.b_enc_off;
    device const half*  W_blk   = weights_f16 + fp.w_blk_off;
    device const half*  W_blk_T = weights_f16 + fp.w_blk_t_off;
    device const float* b_blk   = weights_f32 + fp.b_blk_off;
    device const half*  W_act   = weights_f16 + fp.w_act_off;
    device const float* b_act   = weights_f32 + fp.b_act_off;
    device const half*  W_crt   = weights_f16 + fp.w_crt_off;
    device const float* b_crt   = weights_f32 + fp.b_crt_off;
    device const float* log_s   = weights_f32 + fp.log_std_off;

    const float adv_mean    = (pp.normalize_adv != 0u) ? metrics->adv_mean    : 0.0f;
    const float adv_inv_std = (pp.normalize_adv != 0u) ? metrics->adv_inv_std : 1.0f;
    const uint  K_obs       = FLASH_SPECIALIZED ? FLASH_K_OBS_FC : fp.obs_dim_pad;
    const uint  O           = FLASH_SPECIALIZED ? FLASH_O_FC     : pp.actor_out_dim;
    const uint  MB          = FLASH_SPECIALIZED ? FLASH_MB_FC    : fp.MB;
    const uint  R_loop      = FLASH_HAS_LOOP_FC ? FLASH_LOOP_DEPTH_FC : max(1u, fp.loop_depth);
    const uint  spec_flags  = FLASH_SPECIALIZED ? FLASH_FLAGS_FC
        : ((fp.contiguous      != 0u ? FLASH_SPEC_CONTIGUOUS  : 0u) | (fp.use_obs_rms != 0u ? FLASH_SPEC_OBS_RMS : 0u) |
           (pp.use_symlog      != 0u ? FLASH_SPEC_SYMLOG      : 0u) |
           (pp.use_action_mask != 0u ? FLASH_SPEC_ACTION_MASK : 0u) |
           (fp.adv_contiguous  != 0u ? FLASH_SPEC_ADV_CONTIG  : 0u) |
           ((!mp_is_continuous(pp.action_type) && pp.action_branches == 1u && pp.actor_out_dim <= 8u)
                ? FLASH_SPEC_LANE_LOSS : 0u));
    const bool  contig      = (spec_flags & FLASH_SPEC_CONTIGUOUS)  != 0u;
    const bool  use_rms     = (spec_flags & FLASH_SPEC_OBS_RMS)     != 0u;
    const bool  use_symlog  = (spec_flags & FLASH_SPEC_SYMLOG)      != 0u;
    const bool  use_mask    = (spec_flags & FLASH_SPEC_ACTION_MASK) != 0u;
    const bool  adv_contig  = (spec_flags & FLASH_SPEC_ADV_CONTIG)  != 0u;
    const bool  lane_loss   = CompactLane ? true : ((spec_flags & FLASH_SPEC_LANE_LOSS) != 0u);

    device half* tg_loop_cache = (R_loop > 1u)
        ? ((device half*)(partials + (size_t)S * (fp.padded_params + 8u)) + (size_t)tgid * (MAX_LOOP_DEPTH * 4096u))
        : nullptr;

    const uint er   = lid >> 4;
    const uint ec4  = lid & 15u;
    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);

    const uint K8        = (K_obs + 7u) & ~7u;
    const uint K_c0      = min(64u, K8);
    const uint K_c1      = (K8 > 64u) ? (K8 - 64u) : 0u;
    const bool head_8    = CompactLane ? true : (O < 8u);
    const uint crt_row   = head_8 ? O : 12u;
    const uint da_stride = CompactLane ? 8u : 20u;

    const uint enc0_f0 = (K_c0 / 8u + 1u) / 2u;
    const uint enc0_f1 = (K_c0 / 8u) - enc0_f0;
    const uint enc0_c1 = enc0_f0 * 8u;
    const uint enc1_f0 = (K_c1 / 8u + 1u) / 2u;
    const uint enc1_f1 = (K_c1 / 8u) - enc1_f0;
    const uint enc1_c1 = enc1_f0 * 8u;

    if (PinWblk) {
        for (uint idx = lid; idx < 1024u; idx += 256u) {
            *(threadgroup half4*)(sWblk + idx * 4u) = *(device const half4*)(W_blk + idx * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint   e_head    = lid >> 3;
    const uint   sub_head  = lid & 7u;
    const uint   d0_head   = sub_head * 8u;
    const ushort base_lane = (ushort)(lane & ~7u);

    const float4 wc0 = float4(*(device const half4*)(W_crt + d0_head + 0u));
    const float4 wc1 = float4(*(device const half4*)(W_crt + d0_head + 4u));
    const float  bc0 = b_crt[0];

    for (uint ti = t_start; ti < t_end; ++ti) {
        const uint m0 = ti * 32u;

        // STAGE 1: Encoder Forward in <= 2 streamed 64-col obs chunks -> sBuf0 (s0/u0), sBuf1 (h0)
        {
            simdgroup_float8x8 acc[2][2];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint idx = lid; idx < 512u; idx += 256u) {
                const uint r  = idx >> 4;
                const uint c4 = idx & 15u;
                *(threadgroup half4*)(sBuf2 + r * 64u + c4 * 4u) =
                    flash_load_obs4_s(obs, perm, rms_mean, rms_inv_std, m0 + r, c4 * 4u, N, fp, K_obs, MB, contig, use_rms);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < K_c0; kk += 8u) {
                simdgroup_half8x8 af[2], bf[2];
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sBuf2 + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                if (has_wt) {
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_load(bf[j], W_enc_T + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                } else {
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_load(bf[j], W_enc + (size_t)(fwd_n * 16u + j * 8u) * K_obs + kk, K_obs, 0, true);
                }
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }

            if (K8 > 64u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lid; idx < 512u; idx += 256u) {
                    const uint r  = idx >> 4;
                    const uint c4 = idx & 15u;
                    *(threadgroup half4*)(sBuf2 + r * 64u + c4 * 4u) =
                        flash_load_obs4_s(obs, perm, rms_mean, rms_inv_std, m0 + r, 64u + c4 * 4u, N, fp, K_obs, MB, contig, use_rms);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 64u; kk < K8; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[2];
                    for (uint i = 0u; i < 2u; ++i)
                        simdgroup_load(af[i], sBuf2 + (fwd_m * 16u + i * 8u) * 64u + (kk - 64u), 64u);
                    if (has_wt) {
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_load(bf[j], W_enc_T + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                    } else {
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_load(bf[j], W_enc + (size_t)(fwd_n * 16u + j * 8u) * K_obs + kk, K_obs, 0, true);
                    }
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
            }

            for (uint j = 0u; j < 2u; ++j) {
                const uint   c  = fwd_n * 16u + j * 8u + fr_c;
                const float2 be = float2(b_enc[c], b_enc[c + 1u]);
                for (uint i = 0u; i < 2u; ++i) {
                    const uint off = (fwd_m * 16u + i * 8u + fr_r) * 64u + c;
                    float2 u0 = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + be;
                    float2 s0 = flash_sigmoid2(u0);
                    half2  h0 = half2(u0 * s0);
                    *(threadgroup half2*)(sBuf0 + off) = (R_loop == 1u) ? half2(s0) : half2(u0);
                    *(threadgroup half2*)(sBuf1 + off) = h0;
                    if (R_loop > 1u) *(device half2*)(tg_loop_cache + off) = h0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // STAGE 2: Block 0 Forward (R=1 writes u1 -> sBuf2; R>1 ping-pongs sBuf1 <-> sBuf2 in 1 barrier/pass!)
        if (R_loop == 1u) {
            simdgroup_float8x8 acc[2][2];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[2];
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sBuf1 + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                if (PinWblk) {
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_load(bf[j], sWblk + (fwd_n * 16u + j * 8u) * 64u + kk, 64u, 0, true);
                } else if (has_wt) {
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_load(bf[j], W_blk_T + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                } else {
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_load(bf[j], W_blk + (size_t)(fwd_n * 16u + j * 8u) * 64u + kk, 64u, 0, true);
                }
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            for (uint j = 0u; j < 2u; ++j) {
                const uint   c  = fwd_n * 16u + j * 8u + fr_c;
                const float2 bb = float2(b_blk[c], b_blk[c + 1u]);
                for (uint i = 0u; i < 2u; ++i) {
                    const uint off = (fwd_m * 16u + i * 8u + fr_r) * 64u + c;
                    *(threadgroup half2*)(sBuf2 + off) = half2(reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bb);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint r_idx = 0u; r_idx < R_loop; ++r_idx) {
                threadgroup half* sSrc = ((r_idx & 1u) == 0u) ? sBuf1 : sBuf2;
                threadgroup half* sDst = ((r_idx & 1u) == 0u) ? sBuf2 : sBuf1;
                simdgroup_float8x8 acc[2][2];
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[2];
                    for (uint i = 0u; i < 2u; ++i)
                        simdgroup_load(af[i], sSrc + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                    if (PinWblk) {
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_load(bf[j], sWblk + (fwd_n * 16u + j * 8u) * 64u + kk, 64u, 0, true);
                    } else if (has_wt) {
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_load(bf[j], W_blk_T + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                    } else {
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_load(bf[j], W_blk + (size_t)(fwd_n * 16u + j * 8u) * 64u + kk, 64u, 0, true);
                    }
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
                device const float* br = (r_idx == 0u) ? b_blk : (weights_f32 + fp.b_loop_off + (r_idx - 1u) * 64u);
                device const float* gr = weights_f32 + fp.g_loop_off + r_idx * 64u;
                device half* cache_pre = tg_loop_cache + r_idx * 4096u + 2048u;
                device half* cache_hn  = tg_loop_cache + (r_idx + 1u) * 4096u;
                for (uint j = 0u; j < 2u; ++j) {
                    const uint   c  = fwd_n * 16u + j * 8u + fr_c;
                    const float2 bv = float2(br[c], br[c + 1u]);
                    const float2 gv = float2(gr[c], gr[c + 1u]);
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint off = (fwd_m * 16u + i * 8u + fr_r) * 64u + c;
                        half2  pre = half2(reinterpret_cast<thread float2&>(acc[i][j].thread_elements()));
                        *(device half2*)(cache_pre + off) = pre;
                        float2 u   = float2(pre) + bv;
                        float2 s   = flash_sigmoid2(u);
                        float2 hp  = float2(*(threadgroup const half2*)(sSrc + off));
                        half2  hn  = half2(hp + gv * (u * s));
                        *(threadgroup half2*)(sDst + off) = hn;
                        if (r_idx + 1u < R_loop) *(device half2*)(cache_hn + off) = hn;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // STAGE 3: Heads Fwd + Inline PPO Loss/Grad + Head dW
        threadgroup half* sH_top = (R_loop == 1u) ? sBuf2 : (((R_loop & 1u) == 0u) ? sBuf1 : sBuf2);
        threadgroup half* sDH    = (R_loop == 1u) ? sBuf2 : (((R_loop & 1u) == 0u) ? sBuf2 : sBuf1);
        {
            const uint b = m0 + e_head;
            float4 x0 = float4(0.0f), x1 = float4(0.0f);
            float4 s1_0 = float4(0.0f), s1_1 = float4(0.0f);
            if (R_loop == 1u) {
                threadgroup half* u1e = sBuf2 + e_head * 64u + d0_head;
                const float4 u1_0  = float4(*(threadgroup const half4*)(u1e + 0u));
                const float4 u1_1  = float4(*(threadgroup const half4*)(u1e + 4u));
                const float4 sg1_0 = flash_sigmoid4(u1_0);
                const float4 sg1_1 = flash_sigmoid4(u1_1);
                const half4  h1_0  = half4(u1_0 * sg1_0);
                const half4  h1_1  = half4(u1_1 * sg1_1);
                s1_0 = float4(half4(sg1_0));
                s1_1 = float4(half4(sg1_1));
                *(threadgroup half4*)(u1e + 0u) = h1_0;
                *(threadgroup half4*)(u1e + 4u) = h1_1;
                if (b < N) { x0 = float4(h1_0); x1 = float4(h1_1); }
            } else if (b < N) {
                threadgroup const half* xe = sH_top + e_head * 64u + d0_head;
                x0 = float4(*(threadgroup const half4*)(xe + 0u));
                x1 = float4(*(threadgroup const half4*)(xe + 4u));
            }

            float acc_v = dot(x0, wc0) + dot(x1, wc1);
            acc_v += simd_shuffle_xor(acc_v, 1u);
            acc_v += simd_shuffle_xor(acc_v, 2u);
            acc_v += simd_shuffle_xor(acc_v, 4u);
            const float val = acc_v + bc0;

            threadgroup float* log_row = CompactLane ? nullptr : (sLog + e_head * 12u);
            float my_logit = 0.0f;
            for (uint a = 0u; a < O; ++a) {
                device const half* wa = W_act + (size_t)a * 64u + d0_head;
                float acc_a = dot(x0, float4(*(device const half4*)(wa + 0u)))
                            + dot(x1, float4(*(device const half4*)(wa + 4u)));
                acc_a += simd_shuffle_xor(acc_a, 1u);
                acc_a += simd_shuffle_xor(acc_a, 2u);
                acc_a += simd_shuffle_xor(acc_a, 4u);
                if (sub_head == a) my_logit = acc_a + b_act[a];
                if (!CompactLane && !lane_loss && sub_head == 0u) log_row[a] = acc_a + b_act[a];
            }

            float d_val = 0.0f;
            threadgroup half* da_row = sDAct + e_head * da_stride;
            if (lane_loss) {
                da_row[sub_head] = 0.0h;
                if (!head_8) da_row[sub_head + 8u] = 0.0h;
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else if (sub_head == 0u) {
                const uint z_end = head_8 ? 8u : 16u;
                for (uint a = 0u; a < z_end; ++a) da_row[a] = 0.0h;
            }

            if (lane_loss && b < N) {
                uint  src_i    = flash_map_idx_s(b, perm, fp, MB, contig);
                uint  adv_i    = adv_contig ? b : src_i;
                float clip_c   = pp.clip_coef;
                float v_clip_c = (pp.vf_clip_coef > 0.0f) ? pp.vf_clip_coef : clip_c;
                float adv      = (advantages[adv_i] - adv_mean) * adv_inv_std;
                uint  chosen   = (uint)((device const int32_t*)actions)[src_i];
                bool  is_act   = sub_head < O;
                bool  legal    = is_act;
                if (use_mask) {
                    bool m_legal = is_act && masks[(size_t)src_i * O + sub_head] != 0u;
                    uint any     = m_legal ? 1u : 0u;
                    any |= simd_shuffle_xor(any, 1u);
                    any |= simd_shuffle_xor(any, 2u);
                    any |= simd_shuffle_xor(any, 4u);
                    legal = (any != 0u) ? m_legal : is_act;
                }
                float mx = legal ? my_logit : -1e30f;
                mx = max(mx, simd_shuffle_xor(mx, 1u));
                mx = max(mx, simd_shuffle_xor(mx, 2u));
                mx = max(mx, simd_shuffle_xor(mx, 4u));
                float se = legal ? exp(my_logit - mx) : 0.0f;
                se += simd_shuffle_xor(se, 1u);
                se += simd_shuffle_xor(se, 2u);
                se += simd_shuffle_xor(se, 4u);
                float lp = my_logit - (mx + log(se));
                float pr = legal ? exp(lp) : 0.0f;
                float eb = legal ? -pr * lp : 0.0f;
                eb += simd_shuffle_xor(eb, 1u);
                eb += simd_shuffle_xor(eb, 2u);
                eb += simd_shuffle_xor(eb, 4u);
                float new_lp    = simd_shuffle(legal ? lp : -1e30f, (ushort)(base_lane + chosen));
                float log_ratio = new_lp - old_logprobs[src_i];
                float ratio     = exp(clamp(log_ratio, -20.0f, 20.0f));
                float pg1       = -adv * ratio;
                bool  pg_clip   = fabs(ratio - 1.0f) > clip_c;
                float pg2       = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
                float g_logp    = (pg_clip && pg2 > pg1) ? 0.0f : (-adv * ratio);
                if (legal) {
                    float ind = (sub_head == chosen) ? 1.0f : 0.0f;
                    da_row[sub_head] = mp_gh(g_logp * (ind - pr) + pp.ent_coef * pr * (lp + eb));
                }

                float old_v  = use_symlog ? mp_symlog(old_values[src_i]) : old_values[src_i];
                float ret    = use_symlog ? mp_symlog(returns[adv_i])    : returns[adv_i];
                float v_diff = val - ret;
                float vl_u   = v_diff * v_diff;
                bool  v_clip = fabs(val - old_v) > v_clip_c;
                float vc_d   = (old_v + clamp(val - old_v, -v_clip_c, v_clip_c)) - ret;
                float vl_c   = vc_d * vc_d;
                d_val        = (v_clip && vl_c > vl_u) ? 0.0f : (pp.vf_coef * v_diff);
                if (sub_head == 0u) {
                    da_row[crt_row] = mp_gh(d_val);
                    acc_pg  += (pg_clip && pg2 > pg1) ? pg2 : pg1;
                    acc_vf  += 0.5f * ((v_clip && vl_c > vl_u) ? vl_c : vl_u);
                    acc_ent += eb;
                    acc_kl  += (ratio - 1.0f) - log_ratio;
                    acc_cf  += pg_clip ? 1.0f : 0.0f;
                }
            } else if (!CompactLane && !lane_loss && sub_head == 0u && b < N) {
                uint  src_i    = flash_map_idx_s(b, perm, fp, MB, contig);
                uint  adv_i    = adv_contig ? b : src_i;
                float clip_c   = pp.clip_coef;
                float v_clip_c = (pp.vf_clip_coef > 0.0f) ? pp.vf_clip_coef : clip_c;
                float vf_c     = pp.vf_coef;
                float ent_c    = pp.ent_coef;
                float adv      = (advantages[adv_i] - adv_mean) * adv_inv_std;

                float pg_l = 0.0f, ent_l = 0.0f, kl_l = 0.0f, cf_l = 0.0f;
                if (mp_is_continuous(pp.action_type)) {
                    uint D = pp.action_branches;
                    bool squashed = (pp.action_type == ACT_CONTINUOUS_TANH);
                    device const float* act_f = (device const float*)actions + (size_t)src_i * D;
                    const float half_log_2pi = 0.9189385332f;
                    float new_lp = 0.0f;
                    for (uint d = 0u; d < D; ++d) {
                        float mu = log_row[d];
                        float ls = clamp(log_s[d], -4.0f, 1.5f);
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
                        log_row[d] = u;
                        new_lp += -0.5f * u * u - ls - half_log_2pi - log_det;
                        ent_l  += ls + 0.5f + half_log_2pi;
                    }
                    float log_ratio = new_lp - old_logprobs[src_i];
                    float ratio = exp(clamp(log_ratio, -20.0f, 20.0f));
                    kl_l = (ratio - 1.0f) - log_ratio;
                    cf_l = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;
                    float pg1 = -adv * ratio;
                    bool pg_clip = fabs(ratio - 1.0f) > clip_c;
                    float pg2 = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
                    pg_l = (pg_clip && pg2 > pg1) ? pg2 : pg1;
                    float g_logp = (pg_clip && pg2 > pg1) ? 0.0f : (-adv * ratio);
                    for (uint d = 0u; d < D; ++d) {
                        float u = log_row[d];
                        float raw_ls = log_s[d];
                        float ls = clamp(raw_ls, -4.0f, 1.5f);
                        da_row[d] = mp_gh(g_logp * u * exp(-ls));
                        log_row[d] = (raw_ls > -4.0f && raw_ls < 1.5f) ? (g_logp * (u * u - 1.0f) - ent_c) : 0.0f;
                    }
                } else {
                    uint K_br = pp.action_branches;
                    device const int32_t* act_i = (device const int32_t*)actions + (size_t)src_i * K_br;
                    float new_lp = 0.0f;
                    uint off = 0u;
                    for (uint br = 0u; br < K_br; ++br) {
                        uint bs = pp.branch_sizes[br];
                        bool any_legal = false;
                        if (use_mask) {
                            for (uint a = 0u; a < bs; ++a)
                                if (masks[(size_t)src_i * O + off + a] != 0u) { any_legal = true; break; }
                        }
                        bool apply_m = use_mask && any_legal;
                        float max_l = -1e30f;
                        for (uint a = 0u; a < bs; ++a)
                            if (!apply_m || masks[(size_t)src_i * O + off + a] != 0u)
                                max_l = max(max_l, log_row[off + a]);
                        float sum_e = 0.0f;
                        for (uint a = 0u; a < bs; ++a)
                            if (!apply_m || masks[(size_t)src_i * O + off + a] != 0u)
                                sum_e += exp(log_row[off + a] - max_l);
                        float lse = max_l + log(sum_e);
                        float eb = 0.0f;
                        for (uint a = 0u; a < bs; ++a) {
                            if (!apply_m || masks[(size_t)src_i * O + off + a] != 0u) {
                                float lp = log_row[off + a] - lse;
                                log_row[off + a] = lp;
                                eb -= exp(lp) * lp;
                            } else {
                                log_row[off + a] = -1e30f;
                            }
                        }
                        ent_l += eb;
                        new_lp += log_row[off + (uint)act_i[br]];
                        off += bs;
                    }
                    float log_ratio = new_lp - old_logprobs[src_i];
                    float ratio = exp(clamp(log_ratio, -20.0f, 20.0f));
                    kl_l = (ratio - 1.0f) - log_ratio;
                    cf_l = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;
                    float pg1 = -adv * ratio;
                    bool pg_clip = fabs(ratio - 1.0f) > clip_c;
                    float pg2 = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
                    pg_l = (pg_clip && pg2 > pg1) ? pg2 : pg1;
                    float g_logp = (pg_clip && pg2 > pg1) ? 0.0f : (-adv * ratio);
                    off = 0u;
                    for (uint br = 0u; br < K_br; ++br) {
                        uint bs = pp.branch_sizes[br];
                        uint chosen = (uint)act_i[br];
                        float eb = 0.0f;
                        for (uint a = 0u; a < bs; ++a) {
                            float lp = log_row[off + a];
                            if (lp > -1e20f) eb -= exp(lp) * lp;
                        }
                        for (uint a = 0u; a < bs; ++a) {
                            float lp = log_row[off + a];
                            if (lp > -1e20f) {
                                float pr = exp(lp);
                                float ind = (a == chosen) ? 1.0f : 0.0f;
                                da_row[off + a] = mp_gh(g_logp * (ind - pr) + ent_c * pr * (lp + eb));
                            }
                        }
                        off += bs;
                    }
                }

                float old_v  = use_symlog ? mp_symlog(old_values[src_i]) : old_values[src_i];
                float ret    = use_symlog ? mp_symlog(returns[adv_i])    : returns[adv_i];
                float v_diff = val - ret;
                float vl_u   = v_diff * v_diff;
                bool  v_clip = fabs(val - old_v) > v_clip_c;
                float vc_d   = (old_v + clamp(val - old_v, -v_clip_c, v_clip_c)) - ret;
                float vl_c   = vc_d * vc_d;
                d_val        = (v_clip && vl_c > vl_u) ? 0.0f : (vf_c * v_diff);
                da_row[crt_row] = mp_gh(d_val);

                acc_pg  += pg_l;
                acc_vf  += 0.5f * ((v_clip && vl_c > vl_u) ? vl_c : vl_u);
                acc_ent += ent_l;
                acc_kl  += kl_l;
                acc_cf  += cf_l;
            } else if (!CompactLane && sub_head == 0u && mp_is_continuous(pp.action_type)) {
                for (uint d = 0u; d < O; ++d) log_row[d] = 0.0f;
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float dv_b = simd_shuffle(d_val, base_lane);
            float4 dx0 = dv_b * wc0, dx1 = dv_b * wc1;
            for (uint a = 0u; a < O; ++a) {
                const float dl_b = float(da_row[a]);
                device const half* wa = W_act + (size_t)a * 64u + d0_head;
                dx0 += dl_b * float4(*(device const half4*)(wa + 0u));
                dx1 += dl_b * float4(*(device const half4*)(wa + 4u));
            }

            half4 du1_0 = half4(0.0h), du1_1 = half4(0.0h);
            if (R_loop == 1u) {
                if (b < N) {
                    du1_0 = half4(dx0 * (s1_0 + x0 * (1.0f - s1_0)));
                    du1_1 = half4(dx1 * (s1_1 + x1 * (1.0f - s1_1)));
                }
            } else {
                threadgroup half* dhe = sDH + e_head * 64u + d0_head;
                *(threadgroup half4*)(dhe + 0u) = (b < N) ? half4(dx0) : half4(0.0h);
                *(threadgroup half4*)(dhe + 4u) = (b < N) ? half4(dx1) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lid <= crt_row) {
                float s = 0.0f;
                for (uint e = 0u; e < 32u; ++e) s += float(sDAct[e * da_stride + lid]);
                acc_db_head += s;
            } else if (!CompactLane && mp_is_continuous(pp.action_type) && lid >= 16u && lid < 16u + pp.action_branches) {
                uint d = lid - 16u;
                float s = 0.0f;
                for (uint e = 0u; e < 32u; ++e) s += sLog[e * 12u + d];
                acc_dls_col += s;
            }

            if (head_8) {
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af, bf0;
                    simdgroup_load(af,  sDAct  + kk * da_stride, da_stride, 0, true);
                    simdgroup_load(bf0, sH_top + kk * 64u + sgid * 8u, 64u, 0, false);
                    simdgroup_multiply_accumulate(acc_dW_head[0], af, bf0, acc_dW_head[0]);
                }
            } else {
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af, bf0, bf1;
                    simdgroup_load(af,  sDAct  + kk * da_stride + hm * 8u, da_stride, 0, true);
                    simdgroup_load(bf0, sH_top + kk * 64u + hn * 16u + 0u, 64u, 0, false);
                    simdgroup_load(bf1, sH_top + kk * 64u + hn * 16u + 8u, 64u, 0, false);
                    simdgroup_multiply_accumulate(acc_dW_head[0], af, bf0, acc_dW_head[0]);
                    simdgroup_multiply_accumulate(acc_dW_head[1], af, bf1, acc_dW_head[1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (R_loop == 1u) {
                threadgroup half* u1e = sBuf2 + e_head * 64u + d0_head;
                *(threadgroup half4*)(u1e + 0u) = du1_0;
                *(threadgroup half4*)(u1e + 4u) = du1_1;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // STAGE 4: Blk0 Backward (R=1 or O(R) Zero-Recompute Looped Backward!)
        if (R_loop == 1u) {
            for (uint q = 0u; q < 2u; ++q) {
                acc_db_blk += float4(*(threadgroup const half4*)(sBuf2 + (q * 16u + er) * 64u + ec4 * 4u));
            }
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sBuf2 + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sBuf1 + kk * 64u + (sg_n * 32u + j * 8u), 64u, 0, false);
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc_dW_blk[i][j], af[i], bf[j], acc_dW_blk[i][j]);
            }

            simdgroup_float8x8 acc_dx[2][2];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    acc_dx[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[2];
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sBuf2 + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                if (PinWblk) {
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_load(bf[j], sWblk + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                } else {
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_load(bf[j], W_blk + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                }
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(acc_dx[i][j], af[i], bf[j], acc_dx[i][j]);
            }
            for (uint j = 0u; j < 2u; ++j) {
                const uint c = fwd_n * 16u + j * 8u + fr_c;
                for (uint i = 0u; i < 2u; ++i) {
                    const uint r   = fwd_m * 16u + i * 8u + fr_r;
                    const uint off = r * 64u + c;
                    float2 du0 = float2(0.0f);
                    if (m0 + r < N) {
                        float2 dx = reinterpret_cast<thread float2&>(acc_dx[i][j].thread_elements());
                        float2 s0 = float2(*(threadgroup const half2*)(sBuf0 + off));
                        float2 h0 = float2(*(threadgroup const half2*)(sBuf1 + off));
                        du0 = dx * (s0 + h0 * (1.0f - s0));
                    }
                    *(threadgroup half2*)(sBuf0 + off) = half2(du0);
                    acc_db_enc2[j] += du0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (int ri = int(R_loop) - 1; ri >= 0; --ri) {
                const uint r_idx = uint(ri);
                device const half*  cache_hr  = tg_loop_cache + r_idx * 4096u;
                device const half*  cache_pre = cache_hr + 2048u;
                device const float* br        = (r_idx == 0u) ? b_blk : (weights_f32 + fp.b_loop_off + (r_idx - 1u) * 64u);
                device const float* gr_w      = weights_f32 + fp.g_loop_off + r_idx * 64u;
                half2 dh_keep[2][2];
                half2 dg_keep[2][2];
                for (uint j = 0u; j < 2u; ++j) {
                    const uint   c  = fwd_n * 16u + j * 8u + fr_c;
                    const float2 bv = float2(br[c], br[c + 1u]);
                    const float2 gv = float2(gr_w[c], gr_w[c + 1u]);
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint row = fwd_m * 16u + i * 8u + fr_r;
                        const uint off = row * 64u + c;
                        *(threadgroup half2*)(sH_top + off) = *(device const half2*)(cache_hr + off);
                        if (m0 + row < N) {
                            half2  dhh    = *(threadgroup const half2*)(sDH + off);
                            float2 dh     = float2(dhh);
                            float2 ur     = float2(*(device const half2*)(cache_pre + off)) + bv;
                            float2 sr     = flash_sigmoid2(ur);
                            float2 silu_u = ur * sr;
                            float2 dsilu  = sr * (1.0f + ur * (1.0f - sr));
                            dh_keep[i][j] = dhh;
                            dg_keep[i][j] = half2(dh * silu_u);
                            *(threadgroup half2*)(sDH + off) = half2(dh * gv * dsilu);
                        } else {
                            dh_keep[i][j] = half2(0.0h);
                            dg_keep[i][j] = half2(0.0h);
                            *(threadgroup half2*)(sDH + off) = half2(0.0h);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if ((lid >> 6) == r_idx) {
                    uint col = lid & 63u;
                    float sb = 0.0f;
                    for (uint rw = 0u; rw < 32u; ++rw) sb += float(sDH[rw * 64u + col]);
                    my_acc_db_loop += sb;
                }

                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[4];
                    for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sDH    + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sH_top + kk * 64u + (sg_n * 32u + j * 8u), 64u, 0, false);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc_dW_blk[i][j], af[i], bf[j], acc_dW_blk[i][j]);
                }

                simdgroup_float8x8 acc_dx[2][2];
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        acc_dx[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[2];
                    for (uint i = 0u; i < 2u; ++i)
                        simdgroup_load(af[i], sDH + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                    if (PinWblk) {
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_load(bf[j], sWblk + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                    } else {
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_load(bf[j], W_blk + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                    }
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_multiply_accumulate(acc_dx[i][j], af[i], bf[j], acc_dx[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint j = 0u; j < 2u; ++j) {
                    const uint c = fwd_n * 16u + j * 8u + fr_c;
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint row = fwd_m * 16u + i * 8u + fr_r;
                        const uint off = row * 64u + c;
                        *(threadgroup half2*)(sH_top + off) = dg_keep[i][j];
                        float2 dh_prev = (m0 + row < N)
                            ? (float2(dh_keep[i][j]) + reinterpret_cast<thread float2&>(acc_dx[i][j].thread_elements()))
                            : float2(0.0f);
                        if (r_idx > 0u) {
                            *(threadgroup half2*)(sDH + off) = half2(dh_prev);
                        } else {
                            float2 u0  = float2(*(threadgroup const half2*)(sBuf0 + off));
                            float2 s0  = flash_sigmoid2(u0);
                            float2 du0 = (m0 + row < N) ? (dh_prev * s0 * (1.0f + u0 * (1.0f - s0))) : float2(0.0f);
                            *(threadgroup half2*)(sBuf0 + off) = half2(du0);
                            acc_db_enc2[j] += du0;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if ((lid >> 6) == r_idx) {
                    uint col = lid & 63u;
                    float sg = 0.0f;
                    for (uint rw = 0u; rw < 32u; ++rw) sg += float(sH_top[rw * 64u + col]);
                    my_acc_dg_loop += sg;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // STAGE 5: Encoder dW_enc0 (cols 0..63) + dW_enc1 (cols 64..127)
        {
            for (uint idx = lid; idx < 512u; idx += 256u) {
                const uint r  = idx >> 4;
                const uint c4 = idx & 15u;
                *(threadgroup half4*)(sBuf2 + r * 64u + c4 * 4u) =
                    flash_load_obs4_s(obs, perm, rms_mean, rms_inv_std, m0 + r, c4 * 4u, N, fp, K_obs, MB, contig, use_rms);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_n == 0u) {
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[4];
                    for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sBuf0 + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                    for (uint j = 0u; j < enc0_f0; ++j) simdgroup_load(bf[j], sBuf2 + kk * 64u + j * 8u, 64u, 0, false);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < enc0_f0; ++j)
                            simdgroup_multiply_accumulate(acc_dW_enc0[i][j], af[i], bf[j], acc_dW_enc0[i][j]);
                }
            } else if (enc0_f1 != 0u) {
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[4];
                    for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sBuf0 + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                    for (uint j = 0u; j < enc0_f1; ++j) simdgroup_load(bf[j], sBuf2 + kk * 64u + enc0_c1 + j * 8u, 64u, 0, false);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < enc0_f1; ++j)
                            simdgroup_multiply_accumulate(acc_dW_enc0[i][j], af[i], bf[j], acc_dW_enc0[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (K8 > 64u) {
                for (uint idx = lid; idx < 512u; idx += 256u) {
                    const uint r  = idx >> 4;
                    const uint c4 = idx & 15u;
                    *(threadgroup half4*)(sBuf2 + r * 64u + c4 * 4u) =
                        flash_load_obs4_s(obs, perm, rms_mean, rms_inv_std, m0 + r, 64u + c4 * 4u, N, fp, K_obs, MB, contig, use_rms);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg_n == 0u) {
                    #pragma unroll
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_half8x8 af[2], bf[4];
                        for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sBuf0 + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                        for (uint j = 0u; j < enc1_f0; ++j) simdgroup_load(bf[j], sBuf2 + kk * 64u + j * 8u, 64u, 0, false);
                        for (uint i = 0u; i < 2u; ++i)
                            for (uint j = 0u; j < enc1_f0; ++j)
                                simdgroup_multiply_accumulate(acc_dW_enc1[i][j], af[i], bf[j], acc_dW_enc1[i][j]);
                    }
                } else if (enc1_f1 != 0u) {
                    #pragma unroll
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_half8x8 af[2], bf[4];
                        for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sBuf0 + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                        for (uint j = 0u; j < enc1_f1; ++j) simdgroup_load(bf[j], sBuf2 + kk * 64u + enc1_c1 + j * 8u, 64u, 0, false);
                        for (uint i = 0u; i < 2u; ++i)
                            for (uint j = 0u; j < enc1_f1; ++j)
                                simdgroup_multiply_accumulate(acc_dW_enc1[i][j], af[i], bf[j], acc_dW_enc1[i][j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // FINAL SLICE FLUSH
    const uint slice_stride = fp.padded_params + 8u;
    device float* pbase = partials + (size_t)tgid * slice_stride;
    for (uint idx = lid; idx < slice_stride; idx += 256u) pbase[idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0u; q < 4u; ++q) {
        if (sg_m == q) {
            if (sg_n == 0u) {
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < enc0_f0; ++j)
                        simdgroup_store(acc_dW_enc0[i][j], sEp + (i * 8u) * 64u + j * 8u, 64u);
            } else {
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < enc0_f1; ++j)
                        simdgroup_store(acc_dW_enc0[i][j], sEp + (i * 8u) * 64u + enc0_c1 + j * 8u, 64u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gc = ec4 * 4u;
        if (gc < K_obs) {
            *(device float4*)(pbase + fp.w_enc_off + (size_t)(q * 16u + er) * K_obs + gc) =
                *(threadgroup float4*)(sEp + er * 64u + gc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (K8 > 64u) {
        for (uint q = 0u; q < 4u; ++q) {
            if (sg_m == q) {
                if (sg_n == 0u) {
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < enc1_f0; ++j)
                            simdgroup_store(acc_dW_enc1[i][j], sEp + (i * 8u) * 64u + j * 8u, 64u);
                } else {
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < enc1_f1; ++j)
                            simdgroup_store(acc_dW_enc1[i][j], sEp + (i * 8u) * 64u + enc1_c1 + j * 8u, 64u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint gc = 64u + ec4 * 4u;
            if (gc < K_obs) {
                *(device float4*)(pbase + fp.w_enc_off + (size_t)(q * 16u + er) * K_obs + gc) =
                    *(threadgroup float4*)(sEp + er * 64u + ec4 * 4u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint q = 0u; q < 4u; ++q) {
        if (sg_m == q) {
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc_dW_blk[i][j], sEp + (i * 8u) * 64u + (sg_n * 32u + j * 8u), 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(device float4*)(pbase + fp.w_blk_off + (size_t)(q * 16u + er) * 64u + ec4 * 4u) =
            *(threadgroup float4*)(sEp + er * 64u + ec4 * 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (head_8) {
        simdgroup_store(acc_dW_head[0], sEp + sgid * 8u, 64u);
    } else {
        simdgroup_store(acc_dW_head[0], sEp + (hm * 8u) * 64u + hn * 16u + 0u, 64u);
        simdgroup_store(acc_dW_head[1], sEp + (hm * 8u) * 64u + hn * 16u + 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (er < O) {
        *(device float4*)(pbase + fp.w_act_off + (size_t)er * 64u + ec4 * 4u) =
            *(threadgroup float4*)(sEp + er * 64u + ec4 * 4u);
    } else if (er == crt_row) {
        *(device float4*)(pbase + fp.w_crt_off + ec4 * 4u) =
            *(threadgroup float4*)(sEp + crt_row * 64u + ec4 * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < 2u; ++j) {
        float2 v = acc_db_enc2[j];
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 16u);
        if (fr_r == 0u) *(threadgroup float2*)(sEp + fwd_m * 64u + fwd_n * 16u + j * 8u + fr_c) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 64u) pbase[fp.b_enc_off + lid] = sEp[lid] + sEp[64u + lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (R_loop == 1u) {
        *(threadgroup float4*)(sEp + er * 64u + ec4 * 4u) = acc_db_blk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 64u) {
            float sum = 0.0f;
            for (uint r = 0u; r < 16u; ++r) sum += sEp[r * 64u + lid];
            pbase[fp.b_blk_off + lid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        uint r_own = lid >> 6;
        uint c_own = lid & 63u;
        if (r_own < R_loop) {
            if (r_own == 0u) pbase[fp.b_blk_off + c_own] = my_acc_db_loop;
            else             pbase[fp.b_loop_off + (r_own - 1u) * 64u + c_own] = my_acc_db_loop;
            pbase[fp.g_loop_off + r_own * 64u + c_own] = my_acc_dg_loop;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid < O) {
        pbase[fp.b_act_off + lid] = acc_db_head;
    } else if (lid == crt_row) {
        pbase[fp.b_crt_off] = acc_db_head;
    } else if (!CompactLane && mp_is_continuous(pp.action_type) && lid >= 16u && lid < 16u + pp.action_branches) {
        pbase[fp.log_std_off + (lid - 16u)] = acc_dls_col;
    }
    if (sub_head == 0u) {
        sEp[e_head * 8u + 0u] = acc_pg;
        sEp[e_head * 8u + 1u] = acc_vf;
        sEp[e_head * 8u + 2u] = acc_ent;
        sEp[e_head * 8u + 3u] = acc_kl;
        sEp[e_head * 8u + 4u] = acc_cf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 5u) {
        float sum = 0.0f;
        for (uint e = 0u; e < 32u; ++e) sum += sEp[e * 8u + lid];
        pbase[fp.padded_params + lid] = sum;
    }
}

kernel void flash_ppo_train_h64_k128_2tg_f16(
    device const half*          obs          [[buffer(0)]],
    device const void*          actions      [[buffer(1)]],
    device const float*         old_logprobs [[buffer(2)]],
    device const float*         old_values   [[buffer(3)]],
    device const float*         advantages   [[buffer(4)]],
    device const float*         returns      [[buffer(5)]],
    device const uint8_t*       masks        [[buffer(6)]],
    device const uint32_t*      perm         [[buffer(7)]],
    device const half*          weights_f16  [[buffer(8)]],
    device const float*         weights_f32  [[buffer(9)]],
    device const float*         rms_mean     [[buffer(10)]],
    device const float*         rms_inv_std  [[buffer(11)]],
    device const PpoMetricsBuf* metrics      [[buffer(12)]],
    device float*               partials     [[buffer(13)]],
    constant FlashPpoParams&    fp           [[buffer(14)]],
    constant PpoLossParams&     pp           [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid  [[thread_index_in_threadgroup]]
) {
    // 12,800 B <= 16,384 B Apple9 2-TG/core ceiling!
    threadgroup float4 sB0_4[256];
    threadgroup float4 sB1_4[256];
    threadgroup float4 sB2_4[256];
    threadgroup float4 sDA_4[32];
    flash_ppo_train_h64_k128_body<true, false>(
        obs, actions, old_logprobs, old_values, advantages, returns, masks, perm,
        weights_f16, weights_f32, rms_mean, rms_inv_std, metrics, partials, fp, pp,
        nullptr, (threadgroup half*)sB0_4, (threadgroup half*)sB1_4,
        (threadgroup half*)sB2_4, (threadgroup half*)sDA_4, nullptr,
        tgid, sgid, lane, lid);
}

kernel void flash_ppo_train_h64_k128_1tg_f16(
    device const half*          obs          [[buffer(0)]],
    device const void*          actions      [[buffer(1)]],
    device const float*         old_logprobs [[buffer(2)]],
    device const float*         old_values   [[buffer(3)]],
    device const float*         advantages   [[buffer(4)]],
    device const float*         returns      [[buffer(5)]],
    device const uint8_t*       masks        [[buffer(6)]],
    device const uint32_t*      perm         [[buffer(7)]],
    device const half*          weights_f16  [[buffer(8)]],
    device const float*         weights_f32  [[buffer(9)]],
    device const float*         rms_mean     [[buffer(10)]],
    device const float*         rms_inv_std  [[buffer(11)]],
    device const PpoMetricsBuf* metrics      [[buffer(12)]],
    device float*               partials     [[buffer(13)]],
    constant FlashPpoParams&    fp           [[buffer(14)]],
    constant PpoLossParams&     pp           [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid  [[thread_index_in_threadgroup]]
) {
    // 20,992 B <= 32,768 B Apple9 SRAM with W_blk[64, 64] SRAM-pinned!
    threadgroup float4 sWb_4[512];
    threadgroup float4 sB0_4[256];
    threadgroup float4 sB1_4[256];
    threadgroup float4 sB2_4[256];
    threadgroup float4 sDA_4[32];
    flash_ppo_train_h64_k128_body<true, true>(
        obs, actions, old_logprobs, old_values, advantages, returns, masks, perm,
        weights_f16, weights_f32, rms_mean, rms_inv_std, metrics, partials, fp, pp,
        (threadgroup half*)sWb_4, (threadgroup half*)sB0_4, (threadgroup half*)sB1_4,
        (threadgroup half*)sB2_4, (threadgroup half*)sDA_4, nullptr,
        tgid, sgid, lane, lid);
}

kernel void flash_ppo_train_h64_k128_gen_f16(
    device const half*          obs          [[buffer(0)]],
    device const void*          actions      [[buffer(1)]],
    device const float*         old_logprobs [[buffer(2)]],
    device const float*         old_values   [[buffer(3)]],
    device const float*         advantages   [[buffer(4)]],
    device const float*         returns      [[buffer(5)]],
    device const uint8_t*       masks        [[buffer(6)]],
    device const uint32_t*      perm         [[buffer(7)]],
    device const half*          weights_f16  [[buffer(8)]],
    device const float*         weights_f32  [[buffer(9)]],
    device const float*         rms_mean     [[buffer(10)]],
    device const float*         rms_inv_std  [[buffer(11)]],
    device const PpoMetricsBuf* metrics      [[buffer(12)]],
    device float*               partials     [[buffer(13)]],
    constant FlashPpoParams&    fp           [[buffer(14)]],
    constant PpoLossParams&     pp           [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid  [[thread_index_in_threadgroup]]
) {
    // 15,104 B <= 16,384 B Apple9 2-TG/core ceiling for arbitrary O <= 12 discrete/continuous!
    threadgroup float4 sB0_4[256];
    threadgroup float4 sB1_4[256];
    threadgroup float4 sB2_4[256];
    threadgroup float4 sDA_4[80];
    threadgroup float  sLog[32 * 12];
    flash_ppo_train_h64_k128_body<false, false>(
        obs, actions, old_logprobs, old_values, advantages, returns, masks, perm,
        weights_f16, weights_f32, rms_mean, rms_inv_std, metrics, partials, fp, pp,
        nullptr, (threadgroup half*)sB0_4, (threadgroup half*)sB1_4,
        (threadgroup half*)sB2_4, (threadgroup half*)sDA_4, sLog,
        tgid, sgid, lane, lid);
}

// Fast persistent SRAM-pinned value-only forward for --gae-recompute inside FlashPPO (H=64, K<=128, R=1..4).
kernel void flash_ppo_val_fwd_h64_f16(
    device const half*       obs         [[buffer(0)]],
    device const uint32_t*   perm        [[buffer(1)]],
    device const half*       weights_f16 [[buffer(2)]],
    device const float*      weights_f32 [[buffer(3)]],
    device const float*      rms_mean    [[buffer(4)]],
    device const float*      rms_inv_std [[buffer(5)]],
    device float*            out_values  [[buffer(6)]],
    constant FlashPpoParams& fp          [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint num_groups [[threadgroups_per_grid]]
) {
    // 16,384 B exact Apple9 2-TG/core SRAM ceiling WITH W_blk[64, 64] 100% SRAM-pinned across all tiles!
    threadgroup float4 sWb_4[512];
    threadgroup float4 sA_4[256];
    threadgroup float4 sB_4[256];
    threadgroup half*  sWblk = (threadgroup half*)sWb_4;
    threadgroup half*  sA    = (threadgroup half*)sA_4;
    threadgroup half*  sB    = (threadgroup half*)sB_4;

    const uint MB          = FLASH_SPECIALIZED ? FLASH_MB_FC    : fp.MB;
    const uint N           = fp.T * MB;
    const uint total_tiles = (N + 31u) / 32u;
    const uint tiles_per   = (total_tiles + num_groups - 1u) / num_groups;
    const uint t_start     = tgid * tiles_per;
    const uint t_end       = min(total_tiles, t_start + tiles_per);
    if (t_start >= t_end) return;

    const uint fwd_m = sgid >> 2;
    const uint fwd_n = sgid & 3u;
    const uint fq    = lane >> 2;
    const uint fr_r  = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c  = ((fq & 2u) << 1) + ((lane & 1u) << 1);

    const uint K_obs      = FLASH_SPECIALIZED ? FLASH_K_OBS_FC      : fp.obs_dim_pad;
    const uint K8         = (K_obs + 7u) & ~7u;
    const uint K_c0       = min(64u, K8);
    const uint R_loop     = FLASH_HAS_LOOP_FC ? FLASH_LOOP_DEPTH_FC : max(1u, fp.loop_depth);
    const uint spec_flags = FLASH_SPECIALIZED ? FLASH_FLAGS_FC
        : ((fp.contiguous != 0u ? FLASH_SPEC_CONTIGUOUS : 0u) | (fp.use_obs_rms != 0u ? FLASH_SPEC_OBS_RMS : 0u));
    const bool contig  = (spec_flags & FLASH_SPEC_CONTIGUOUS) != 0u;
    const bool use_rms = (spec_flags & FLASH_SPEC_OBS_RMS)    != 0u;
    const bool has_wt  = fp.w_enc_t_off != 0u;

    device const half*  W_enc   = weights_f16 + fp.w_enc_off;
    device const half*  W_enc_T = weights_f16 + fp.w_enc_t_off;
    device const float* b_enc   = weights_f32 + fp.b_enc_off;
    device const half*  W_blk   = weights_f16 + fp.w_blk_off;
    device const float* b_blk   = weights_f32 + fp.b_blk_off;
    device const half*  W_crt   = weights_f16 + fp.w_crt_off;
    device const float* b_crt   = weights_f32 + fp.b_crt_off;

    for (uint idx = lid; idx < 1024u; idx += 256u) {
        *(threadgroup half4*)(sWblk + idx * 4u) = *(device const half4*)(W_blk + idx * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint   e_head   = lid >> 3;
    const uint   sub_head = lid & 7u;
    const uint   d0_head  = sub_head * 8u;
    const float4 wc0      = float4(*(device const half4*)(W_crt + d0_head + 0u));
    const float4 wc1      = float4(*(device const half4*)(W_crt + d0_head + 4u));
    const float  bc0      = b_crt[0];

    for (uint ti = t_start; ti < t_end; ++ti) {
        const uint m0 = ti * 32u;
        {
            simdgroup_float8x8 acc[2][2];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint idx = lid; idx < 512u; idx += 256u) {
                const uint r  = idx >> 4;
                const uint c4 = idx & 15u;
                *(threadgroup half4*)(sA + r * 64u + c4 * 4u) =
                    flash_load_obs4_s(obs, perm, rms_mean, rms_inv_std, m0 + r, c4 * 4u, N, fp, K_obs, MB, contig, use_rms);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < K_c0; kk += 8u) {
                simdgroup_half8x8 af[2], bf[2];
                for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sA + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                if (has_wt) {
                    for (uint j = 0u; j < 2u; ++j) simdgroup_load(bf[j], W_enc_T + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                } else {
                    for (uint j = 0u; j < 2u; ++j) simdgroup_load(bf[j], W_enc + (size_t)(fwd_n * 16u + j * 8u) * K_obs + kk, K_obs, 0, true);
                }
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            if (K8 > 64u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lid; idx < 512u; idx += 256u) {
                    const uint r  = idx >> 4;
                    const uint c4 = idx & 15u;
                    *(threadgroup half4*)(sA + r * 64u + c4 * 4u) =
                        flash_load_obs4_s(obs, perm, rms_mean, rms_inv_std, m0 + r, 64u + c4 * 4u, N, fp, K_obs, MB, contig, use_rms);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 64u; kk < K8; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[2];
                    for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sA + (fwd_m * 16u + i * 8u) * 64u + (kk - 64u), 64u);
                    if (has_wt) {
                        for (uint j = 0u; j < 2u; ++j) simdgroup_load(bf[j], W_enc_T + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                    } else {
                        for (uint j = 0u; j < 2u; ++j) simdgroup_load(bf[j], W_enc + (size_t)(fwd_n * 16u + j * 8u) * K_obs + kk, K_obs, 0, true);
                    }
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
            }
            for (uint j = 0u; j < 2u; ++j) {
                const uint   c  = fwd_n * 16u + j * 8u + fr_c;
                const float2 be = float2(b_enc[c], b_enc[c + 1u]);
                for (uint i = 0u; i < 2u; ++i) {
                    const uint off = (fwd_m * 16u + i * 8u + fr_r) * 64u + c;
                    float2 u0 = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + be;
                    *(threadgroup half2*)(sB + off) = half2(u0 * flash_sigmoid2(u0));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup half* sTop = sA;
        if (R_loop == 1u) {
            simdgroup_float8x8 acc[2][2];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[2];
                for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sB + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                for (uint j = 0u; j < 2u; ++j) simdgroup_load(bf[j], sWblk + (fwd_n * 16u + j * 8u) * 64u + kk, 64u, 0, true);
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            for (uint j = 0u; j < 2u; ++j) {
                const uint   c  = fwd_n * 16u + j * 8u + fr_c;
                const float2 bb = float2(b_blk[c], b_blk[c + 1u]);
                for (uint i = 0u; i < 2u; ++i) {
                    const uint off = (fwd_m * 16u + i * 8u + fr_r) * 64u + c;
                    float2 u1 = float2(half2(reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bb));
                    *(threadgroup half2*)(sA + off) = half2(u1 * flash_sigmoid2(u1));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint r_idx = 0u; r_idx < R_loop; ++r_idx) {
                threadgroup half* sSrc = ((r_idx & 1u) == 0u) ? sB : sA;
                threadgroup half* sDst = ((r_idx & 1u) == 0u) ? sA : sB;
                simdgroup_float8x8 acc[2][2];
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[2];
                    for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sSrc + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                    for (uint j = 0u; j < 2u; ++j) simdgroup_load(bf[j], sWblk + (fwd_n * 16u + j * 8u) * 64u + kk, 64u, 0, true);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
                device const float* br = (r_idx == 0u) ? b_blk : (weights_f32 + fp.b_loop_off + (r_idx - 1u) * 64u);
                device const float* gr = weights_f32 + fp.g_loop_off + r_idx * 64u;
                for (uint j = 0u; j < 2u; ++j) {
                    const uint   c  = fwd_n * 16u + j * 8u + fr_c;
                    const float2 bv = float2(br[c], br[c + 1u]);
                    const float2 gv = float2(gr[c], gr[c + 1u]);
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint off = (fwd_m * 16u + i * 8u + fr_r) * 64u + c;
                        float2 u  = float2(half2(reinterpret_cast<thread float2&>(acc[i][j].thread_elements()))) + bv;
                        float2 hp = float2(*(threadgroup const half2*)(sSrc + off));
                        *(threadgroup half2*)(sDst + off) = half2(hp + gv * (u * flash_sigmoid2(u)));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            sTop = ((R_loop & 1u) == 0u) ? sB : sA;
        }

        if (m0 + e_head < N) {
            threadgroup const half* xe = sTop + e_head * 64u + d0_head;
            const float4 x0 = float4(*(threadgroup const half4*)(xe + 0u));
            const float4 x1 = float4(*(threadgroup const half4*)(xe + 4u));
            float acc_v = dot(x0, wc0) + dot(x1, wc1);
            acc_v += simd_shuffle_xor(acc_v, 1u);
            acc_v += simd_shuffle_xor(acc_v, 2u);
            acc_v += simd_shuffle_xor(acc_v, 4u);
            if (sub_head == 0u) out_values[m0 + e_head] = acc_v + bc0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void flash_ppo_train_h64_f16(
    device const half*          obs          [[buffer(0)]],
    device const void*          actions      [[buffer(1)]],
    device const float*         old_logprobs [[buffer(2)]],
    device const float*         old_values   [[buffer(3)]],
    device const float*         advantages   [[buffer(4)]],
    device const float*         returns      [[buffer(5)]],
    device const uint8_t*       masks        [[buffer(6)]],
    device const uint32_t*      perm         [[buffer(7)]],
    device const half*          weights_f16  [[buffer(8)]],
    device const float*         weights_f32  [[buffer(9)]],
    device const float*         rms_mean     [[buffer(10)]],
    device const float*         rms_inv_std  [[buffer(11)]],
    device const PpoMetricsBuf* metrics      [[buffer(12)]],
    device float*               partials     [[buffer(13)]],
    constant FlashPpoParams&    fp           [[buffer(14)]],
    constant PpoLossParams&     pp           [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid  [[thread_index_in_threadgroup]]
) {
    // 32,000 B <= 32,768 B Apple9 SRAM: sWe_4[544] keeps BOTH sObs and sH0 in SRAM up to K8 <= 24 (Continuous!).
    threadgroup float4 sWe_4[544];
    threadgroup float4 sWb_4[512];
    threadgroup float4 sU0_4[256];
    threadgroup float4 sU1_4[256];
    threadgroup float4 sWk_4[256];
    threadgroup float4 sDA_4[80];
    threadgroup float  sLog[32 * 12];
    const uint k_obs = FLASH_SPECIALIZED ? FLASH_K_OBS_FC : fp.obs_dim_pad;
    if (k_obs > 64u) {
        flash_ppo_train_h64_k128_body<false, true>(
            obs, actions, old_logprobs, old_values, advantages, returns, masks, perm,
            weights_f16, weights_f32, rms_mean, rms_inv_std, metrics, partials, fp, pp,
            (threadgroup half*)sWb_4, (threadgroup half*)sU0_4, (threadgroup half*)sU1_4,
            (threadgroup half*)sWk_4, (threadgroup half*)sDA_4, sLog,
            tgid, sgid, lane, lid);
        return;
    }
    flash_ppo_train_h64_body<false>(
        obs, actions, old_logprobs, old_values, advantages, returns, masks, perm,
        weights_f16, weights_f32, rms_mean, rms_inv_std, metrics, partials, fp, pp,
        (threadgroup half*)sWe_4, (threadgroup half*)sWb_4, (threadgroup half*)sU0_4,
        (threadgroup half*)sU1_4, (threadgroup half*)sWk_4, (threadgroup half*)sDA_4, sLog,
        tgid, sgid, lane, lid);
}

kernel void flash_ppo_train_h64_fast_f16(
    device const half*          obs          [[buffer(0)]],
    device const void*          actions      [[buffer(1)]],
    device const float*         old_logprobs [[buffer(2)]],
    device const float*         old_values   [[buffer(3)]],
    device const float*         advantages   [[buffer(4)]],
    device const float*         returns      [[buffer(5)]],
    device const uint8_t*       masks        [[buffer(6)]],
    device const uint32_t*      perm         [[buffer(7)]],
    device const half*          weights_f16  [[buffer(8)]],
    device const float*         weights_f32  [[buffer(9)]],
    device const float*         rms_mean     [[buffer(10)]],
    device const float*         rms_inv_std  [[buffer(11)]],
    device const PpoMetricsBuf* metrics      [[buffer(12)]],
    device float*               partials     [[buffer(13)]],
    constant FlashPpoParams&    fp           [[buffer(14)]],
    constant PpoLossParams&     pp           [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid  [[thread_index_in_threadgroup]]
) {
    // 32,768 B exact Apple9 SRAM for single-branch discrete O < 8, K8 <= 40 (Squared + Duel Arena + Breakout MLP!):
    // Reclaims sLog (1536 B) + sDAct padding (768 B) into sWe_4[736], keeping BOTH sObs and sH0 in SRAM up to K8 <= 40!
    threadgroup float4 sWe_4[736];
    threadgroup float4 sWb_4[512];
    threadgroup float4 sU0_4[256];
    threadgroup float4 sU1_4[256];
    threadgroup float4 sWk_4[256];
    threadgroup float4 sDA_4[32];
    flash_ppo_train_h64_body<true>(
        obs, actions, old_logprobs, old_values, advantages, returns, masks, perm,
        weights_f16, weights_f32, rms_mean, rms_inv_std, metrics, partials, fp, pp,
        (threadgroup half*)sWe_4, (threadgroup half*)sWb_4, (threadgroup half*)sU0_4,
        (threadgroup half*)sU1_4, (threadgroup half*)sWk_4, (threadgroup half*)sDA_4,
        (threadgroup float*)sDA_4, tgid, sgid, lane, lid);
}

// ============================================================================
// Double-Occupancy 15.0 KB-SRAM FlashPPO (2 TGs/core = 160 simdgroups on Apple M4!)
// Streams pre-transposed W_enc^T [K8, 64], W_blk^T [64, 64], and W_blk [64, 64] via hardware-coalesced
// non-transposed simdgroup_load(device*) straight from M4's per-core L1 cache, and eliminates sWork (4 KB)
// by holding du1 in registers across the 4-step head dW MMA loop -> 15,360 B <= 16,384 B SRAM!
// ============================================================================
kernel void flash_ppo_train_h64_2tg_f16(
    device const half*          obs          [[buffer(0)]],
    device const void*          actions      [[buffer(1)]],
    device const float*         old_logprobs [[buffer(2)]],
    device const float*         old_values   [[buffer(3)]],
    device const float*         advantages   [[buffer(4)]],
    device const float*         returns      [[buffer(5)]],
    device const uint8_t*       masks        [[buffer(6)]],
    device const uint32_t*      perm         [[buffer(7)]],
    device const half*          weights_f16  [[buffer(8)]],
    device const float*         weights_f32  [[buffer(9)]],
    device const float*         rms_mean     [[buffer(10)]],
    device const float*         rms_inv_std  [[buffer(11)]],
    device const PpoMetricsBuf* metrics      [[buffer(12)]],
    device float*               partials     [[buffer(13)]],
    constant FlashPpoParams&    fp           [[buffer(14)]],
    constant PpoLossParams&     pp           [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid  [[thread_index_in_threadgroup]]
) {
    // 15,360 B <= 16,384 B Apple9 2-TG/core SRAM ceiling!
    threadgroup float4 sObs_4[160];  // [32, 40] half = 2,560 B
    threadgroup float4 sH0_4[256];   // [32, 64] half = 4,096 B
    threadgroup float4 sU0_4[256];   // [32, 64] half = 4,096 B
    threadgroup float4 sU1_4[256];   // [32, 64] half = 4,096 B (aliased as sEp[16, 64] float in slice flush)
    threadgroup float4 sDA_4[32];    // [32,  8] half =   512 B

    threadgroup half*  sObs  = (threadgroup half*)sObs_4;
    threadgroup half*  sH0   = (threadgroup half*)sH0_4;
    threadgroup half*  sU0   = (threadgroup half*)sU0_4;
    threadgroup half*  sU1   = (threadgroup half*)sU1_4;
    threadgroup half*  sDAct = (threadgroup half*)sDA_4;
    threadgroup float* sEp   = (threadgroup float*)sU1_4;

    const uint N = pp.N;
    const uint S = fp.num_slices;
    if (tgid >= S) return;

    const uint total_tiles = (N + 31u) / 32u;
    const uint tiles_per   = (total_tiles + S - 1u) / S;
    const uint t_start     = tgid * tiles_per;
    const uint t_end       = min(total_tiles, t_start + tiles_per);

    const uint fwd_m = sgid >> 2;
    const uint fwd_n = sgid & 3u;
    const uint sg_m  = sgid >> 1;
    const uint sg_n  = sgid & 1u;

    simdgroup_float8x8 acc_dW_blk[2][4];
    simdgroup_float8x8 acc_dW_enc[2][4];
    simdgroup_float8x8 acc_dW_head = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc_dW_blk[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_dW_enc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    float4 acc_db_blk     = float4(0.0f);
    float2 acc_db_enc2[2] = {float2(0.0f), float2(0.0f)};
    float  acc_db_head    = 0.0f;
    float  acc_pg = 0.0f, acc_vf = 0.0f, acc_ent = 0.0f, acc_kl = 0.0f, acc_cf = 0.0f;

    device const half*  W_enc_T = weights_f16 + fp.w_enc_t_off;
    device const float* b_enc   = weights_f32 + fp.b_enc_off;
    device const half*  W_blk   = weights_f16 + fp.w_blk_off;
    device const half*  W_blk_T = weights_f16 + fp.w_blk_t_off;
    device const float* b_blk   = weights_f32 + fp.b_blk_off;
    device const half*  W_act   = weights_f16 + fp.w_act_off;
    device const float* b_act   = weights_f32 + fp.b_act_off;
    device const half*  W_crt   = weights_f16 + fp.w_crt_off;
    device const float* b_crt   = weights_f32 + fp.b_crt_off;

    const float adv_mean    = (pp.normalize_adv != 0u) ? metrics->adv_mean    : 0.0f;
    const float adv_inv_std = (pp.normalize_adv != 0u) ? metrics->adv_inv_std : 1.0f;
    const uint  K_obs       = FLASH_SPECIALIZED ? FLASH_K_OBS_FC : fp.obs_dim_pad;
    const uint  O           = FLASH_SPECIALIZED ? FLASH_O_FC     : pp.actor_out_dim;
    const uint  MB          = FLASH_SPECIALIZED ? FLASH_MB_FC    : fp.MB;
    const uint  spec_flags  = FLASH_SPECIALIZED ? FLASH_FLAGS_FC
        : ((fp.contiguous      != 0u ? FLASH_SPEC_CONTIGUOUS  : 0u) | (fp.use_obs_rms != 0u ? FLASH_SPEC_OBS_RMS : 0u) |
           (pp.use_symlog      != 0u ? FLASH_SPEC_SYMLOG      : 0u) |
           (pp.use_action_mask != 0u ? FLASH_SPEC_ACTION_MASK : 0u) |
           (fp.adv_contiguous  != 0u ? FLASH_SPEC_ADV_CONTIG  : 0u));
    const bool  contig      = (spec_flags & FLASH_SPEC_CONTIGUOUS)  != 0u;
    const bool  use_rms     = (spec_flags & FLASH_SPEC_OBS_RMS)     != 0u;
    const bool  use_symlog  = (spec_flags & FLASH_SPEC_SYMLOG)      != 0u;
    const bool  use_mask    = (spec_flags & FLASH_SPEC_ACTION_MASK) != 0u;
    const bool  adv_contig  = (spec_flags & FLASH_SPEC_ADV_CONTIG)  != 0u;

    const uint er   = lid >> 4;
    const uint ec4  = lid & 15u;
    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);

    const uint K8       = (K_obs + 7u) & ~7u;
    const uint crt_row  = O;
    const uint enc_f0   = (K8 / 8u + 1u) / 2u;
    const uint enc_f1   = K8 / 8u - enc_f0;
    const uint enc_c1   = enc_f0 * 8u;

    const uint   e_head    = lid >> 3;
    const uint   sub_head  = lid & 7u;
    const uint   d0_head   = sub_head * 8u;
    const ushort base_lane = (ushort)(lane & ~7u);

    const float4 wc0 = float4(*(device const half4*)(W_crt + d0_head + 0u));
    const float4 wc1 = float4(*(device const half4*)(W_crt + d0_head + 4u));
    const float  bc0 = b_crt[0];

    for (uint ti = t_start; ti < t_end; ++ti) {
        const uint m0 = ti * 32u;

        // STAGE 1: Encoder Fwd (non-transposed L1 simdgroup_load of W_enc^T)
        {
            simdgroup_float8x8 acc[2][2];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint idx = lid; idx < 512u; idx += 256u) {
                const uint r  = idx >> 4;
                const uint c4 = idx & 15u;
                if (c4 * 4u < K8) {
                    *(threadgroup half4*)(sObs + r * K8 + c4 * 4u) =
                        flash_load_obs4_s(obs, perm, rms_mean, rms_inv_std, m0 + r, c4 * 4u, N, fp, K_obs, MB, contig, use_rms);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < K_obs; kk += 8u) {
                simdgroup_half8x8 af[2], bf[2];
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sObs + (fwd_m * 16u + i * 8u) * K8 + kk, K8);
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_load(bf[j], W_enc_T + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            for (uint j = 0u; j < 2u; ++j) {
                const uint c    = fwd_n * 16u + j * 8u + fr_c;
                const float2 be = float2(b_enc[c], b_enc[c + 1u]);
                for (uint i = 0u; i < 2u; ++i) {
                    const uint off = (fwd_m * 16u + i * 8u + fr_r) * 64u + c;
                    float2 u0 = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + be;
                    float2 s0 = flash_sigmoid2(u0);
                    *(threadgroup half2*)(sU0 + off) = half2(s0);
                    *(threadgroup half2*)(sH0 + off) = half2(u0 * s0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // STAGE 2: Block 0 Fwd (non-transposed L1 simdgroup_load of W_blk^T -> writes pre-SiLU u1 to sU1)
        {
            simdgroup_float8x8 acc[2][2];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[2];
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sH0 + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_load(bf[j], W_blk_T + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            for (uint j = 0u; j < 2u; ++j) {
                const uint c    = fwd_n * 16u + j * 8u + fr_c;
                const float2 bb = float2(b_blk[c], b_blk[c + 1u]);
                for (uint i = 0u; i < 2u; ++i) {
                    const uint off = (fwd_m * 16u + i * 8u + fr_r) * 64u + c;
                    *(threadgroup half2*)(sU1 + off) = half2(reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bb);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // STAGE 3: Heads Fwd + 8-Lane PPO Loss + Head dW + Register-Held du1 (0 B sWork!)
        {
            const uint b = m0 + e_head;
            threadgroup half* u1e = sU1 + e_head * 64u + d0_head;
            const float4 u1_0  = float4(*(threadgroup const half4*)(u1e + 0u));
            const float4 u1_1  = float4(*(threadgroup const half4*)(u1e + 4u));
            const float4 sg1_0 = flash_sigmoid4(u1_0);
            const float4 sg1_1 = flash_sigmoid4(u1_1);
            const half4  h1_0  = half4(u1_0 * sg1_0);
            const half4  h1_1  = half4(u1_1 * sg1_1);
            const float4 s1_0  = float4(half4(sg1_0));
            const float4 s1_1  = float4(half4(sg1_1));
            *(threadgroup half4*)(u1e + 0u) = h1_0;
            *(threadgroup half4*)(u1e + 4u) = h1_1;

            const float4 x0 = (b < N) ? float4(h1_0) : float4(0.0f);
            const float4 x1 = (b < N) ? float4(h1_1) : float4(0.0f);

            float acc_v = dot(x0, wc0) + dot(x1, wc1);
            acc_v += simd_shuffle_xor(acc_v, 1u);
            acc_v += simd_shuffle_xor(acc_v, 2u);
            acc_v += simd_shuffle_xor(acc_v, 4u);
            const float val = acc_v + bc0;

            float my_logit = 0.0f;
            for (uint a = 0u; a < O; ++a) {
                device const half* wa = W_act + (size_t)a * 64u + d0_head;
                float acc_a = dot(x0, float4(*(device const half4*)(wa + 0u)))
                            + dot(x1, float4(*(device const half4*)(wa + 4u)));
                acc_a += simd_shuffle_xor(acc_a, 1u);
                acc_a += simd_shuffle_xor(acc_a, 2u);
                acc_a += simd_shuffle_xor(acc_a, 4u);
                if (sub_head == a) my_logit = acc_a + b_act[a];
            }

            float d_val = 0.0f;
            threadgroup half* da_row = sDAct + e_head * 8u;
            da_row[sub_head] = 0.0h;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (b < N) {
                uint  src_i    = flash_map_idx_s(b, perm, fp, MB, contig);
                uint  adv_i    = adv_contig ? b : src_i;
                float clip_c   = pp.clip_coef;
                float v_clip_c = (pp.vf_clip_coef > 0.0f) ? pp.vf_clip_coef : clip_c;
                float adv      = (advantages[adv_i] - adv_mean) * adv_inv_std;
                uint  chosen   = (uint)((device const int32_t*)actions)[src_i];
                bool  is_act   = sub_head < O;
                bool  legal    = is_act;
                if (use_mask) {
                    bool m_legal = is_act && masks[(size_t)src_i * O + sub_head] != 0u;
                    uint any     = m_legal ? 1u : 0u;
                    any |= simd_shuffle_xor(any, 1u);
                    any |= simd_shuffle_xor(any, 2u);
                    any |= simd_shuffle_xor(any, 4u);
                    legal = (any != 0u) ? m_legal : is_act;
                }
                float mx = legal ? my_logit : -1e30f;
                mx = max(mx, simd_shuffle_xor(mx, 1u));
                mx = max(mx, simd_shuffle_xor(mx, 2u));
                mx = max(mx, simd_shuffle_xor(mx, 4u));
                float se = legal ? exp(my_logit - mx) : 0.0f;
                se += simd_shuffle_xor(se, 1u);
                se += simd_shuffle_xor(se, 2u);
                se += simd_shuffle_xor(se, 4u);
                float lp = my_logit - (mx + log(se));
                float pr = legal ? exp(lp) : 0.0f;
                float eb = legal ? -pr * lp : 0.0f;
                eb += simd_shuffle_xor(eb, 1u);
                eb += simd_shuffle_xor(eb, 2u);
                eb += simd_shuffle_xor(eb, 4u);
                float new_lp    = simd_shuffle(legal ? lp : -1e30f, (ushort)(base_lane + chosen));
                float log_ratio = new_lp - old_logprobs[src_i];
                float ratio     = exp(clamp(log_ratio, -20.0f, 20.0f));
                float pg1       = -adv * ratio;
                bool  pg_clip   = fabs(ratio - 1.0f) > clip_c;
                float pg2       = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
                float g_logp    = (pg_clip && pg2 > pg1) ? 0.0f : (-adv * ratio);
                if (legal) {
                    float ind = (sub_head == chosen) ? 1.0f : 0.0f;
                    da_row[sub_head] = mp_gh(g_logp * (ind - pr) + pp.ent_coef * pr * (lp + eb));
                }

                float old_v  = use_symlog ? mp_symlog(old_values[src_i]) : old_values[src_i];
                float ret    = use_symlog ? mp_symlog(returns[adv_i])    : returns[adv_i];
                float v_diff = val - ret;
                float vl_u   = v_diff * v_diff;
                bool  v_clip = fabs(val - old_v) > v_clip_c;
                float vc_d   = (old_v + clamp(val - old_v, -v_clip_c, v_clip_c)) - ret;
                float vl_c   = vc_d * vc_d;
                d_val        = (v_clip && vl_c > vl_u) ? 0.0f : (pp.vf_coef * v_diff);
                if (sub_head == 0u) {
                    da_row[crt_row] = mp_gh(d_val);
                    acc_pg  += (pg_clip && pg2 > pg1) ? pg2 : pg1;
                    acc_vf  += 0.5f * ((v_clip && vl_c > vl_u) ? vl_c : vl_u);
                    acc_ent += eb;
                    acc_kl  += (ratio - 1.0f) - log_ratio;
                    acc_cf  += pg_clip ? 1.0f : 0.0f;
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float dv_b = simd_shuffle(d_val, base_lane);
            float4 dx0 = dv_b * wc0, dx1 = dv_b * wc1;
            for (uint a = 0u; a < O; ++a) {
                const float dl_b = float(da_row[a]);
                device const half* wa = W_act + (size_t)a * 64u + d0_head;
                dx0 += dl_b * float4(*(device const half4*)(wa + 0u));
                dx1 += dl_b * float4(*(device const half4*)(wa + 4u));
            }
            const half4 du1_0 = (b < N) ? half4(dx0 * (s1_0 + x0 * (1.0f - s1_0))) : half4(0.0h);
            const half4 du1_1 = (b < N) ? half4(dx1 * (s1_1 + x1 * (1.0f - s1_1))) : half4(0.0h);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lid <= crt_row) {
                float s = 0.0f;
                for (uint e = 0u; e < 32u; ++e) s += float(sDAct[e * 8u + lid]);
                acc_db_head += s;
            }
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 af, bf0;
                simdgroup_load(af,  sDAct + kk * 8u, 8u, 0, true);
                simdgroup_load(bf0, sU1   + kk * 64u + sgid * 8u, 64u, 0, false);
                simdgroup_multiply_accumulate(acc_dW_head, af, bf0, acc_dW_head);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            *(threadgroup half4*)(u1e + 0u) = du1_0;
            *(threadgroup half4*)(u1e + 4u) = du1_1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // STAGE 4: Blk0 Backward (non-transposed L1 simdgroup_load of W_blk!)
        {
            for (uint q = 0u; q < 2u; ++q) {
                acc_db_blk += float4(*(threadgroup const half4*)(sU1 + (q * 16u + er) * 64u + ec4 * 4u));
            }

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sU1 + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sH0 + kk * 64u + (sg_n * 32u + j * 8u), 64u, 0, false);
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc_dW_blk[i][j], af[i], bf[j], acc_dW_blk[i][j]);
            }

            simdgroup_float8x8 acc_dx[2][2];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    acc_dx[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[2];
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sU1   + (fwd_m * 16u + i * 8u) * 64u + kk, 64u);
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_load(bf[j], W_blk + kk * 64u + (fwd_n * 16u + j * 8u), 64u);
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(acc_dx[i][j], af[i], bf[j], acc_dx[i][j]);
            }
            for (uint j = 0u; j < 2u; ++j) {
                const uint c = fwd_n * 16u + j * 8u + fr_c;
                for (uint i = 0u; i < 2u; ++i) {
                    const uint r   = fwd_m * 16u + i * 8u + fr_r;
                    const uint off = r * 64u + c;
                    float2 du0 = float2(0.0f);
                    if (m0 + r < N) {
                        const float2 dx = reinterpret_cast<thread float2&>(acc_dx[i][j].thread_elements());
                        const float2 s0 = float2(*(threadgroup const half2*)(sU0 + off));
                        const float2 h0 = float2(*(threadgroup const half2*)(sH0 + off));
                        du0 = dx * (s0 + h0 * (1.0f - s0));
                    }
                    *(threadgroup half2*)(sU0 + off) = half2(du0);
                    acc_db_enc2[j] += du0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // STAGE 5: Encoder dW_enc += sU0(d_u0)^T @ sObs
        {
            if (sg_n == 0u) {
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[4];
                    for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sU0  + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                    for (uint j = 0u; j < enc_f0; ++j) simdgroup_load(bf[j], sObs + kk * K8 + j * 8u, K8, 0, false);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < enc_f0; ++j)
                            simdgroup_multiply_accumulate(acc_dW_enc[i][j], af[i], bf[j], acc_dW_enc[i][j]);
                }
            } else if (enc_f1 != 0u) {
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[4];
                    for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sU0  + kk * 64u + (sg_m * 16u + i * 8u), 64u, 0, true);
                    for (uint j = 0u; j < enc_f1; ++j) simdgroup_load(bf[j], sObs + kk * K8 + enc_c1 + j * 8u, K8, 0, false);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < enc_f1; ++j)
                            simdgroup_multiply_accumulate(acc_dW_enc[i][j], af[i], bf[j], acc_dW_enc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // FINAL SLICE FLUSH (sEp aliases dead sU1_4 [4,096 B]!)
    const uint slice_stride = fp.padded_params + 8u;
    device float* pbase = partials + (size_t)tgid * slice_stride;
    for (uint idx = lid; idx < slice_stride; idx += 256u) pbase[idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0u; q < 4u; ++q) {
        if (sg_m == q) {
            if (sg_n == 0u) {
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < enc_f0; ++j)
                        simdgroup_store(acc_dW_enc[i][j], sEp + (i * 8u) * 64u + j * 8u, 64u);
            } else {
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < enc_f1; ++j)
                        simdgroup_store(acc_dW_enc[i][j], sEp + (i * 8u) * 64u + enc_c1 + j * 8u, 64u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gc = ec4 * 4u;
        if (gc < K_obs) {
            *(device float4*)(pbase + fp.w_enc_off + (size_t)(q * 16u + er) * K_obs + gc) =
                *(threadgroup float4*)(sEp + er * 64u + gc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint q = 0u; q < 4u; ++q) {
        if (sg_m == q) {
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc_dW_blk[i][j], sEp + (i * 8u) * 64u + (sg_n * 32u + j * 8u), 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(device float4*)(pbase + fp.w_blk_off + (size_t)(q * 16u + er) * 64u + ec4 * 4u) =
            *(threadgroup float4*)(sEp + er * 64u + ec4 * 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc_dW_head, sEp + sgid * 8u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (er < O) {
        *(device float4*)(pbase + fp.w_act_off + (size_t)er * 64u + ec4 * 4u) =
            *(threadgroup float4*)(sEp + er * 64u + ec4 * 4u);
    } else if (er == crt_row) {
        *(device float4*)(pbase + fp.w_crt_off + ec4 * 4u) =
            *(threadgroup float4*)(sEp + crt_row * 64u + ec4 * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < 2u; ++j) {
        float2 v = acc_db_enc2[j];
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 16u);
        if (fr_r == 0u) *(threadgroup float2*)(sEp + fwd_m * 64u + fwd_n * 16u + j * 8u + fr_c) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 64u) {
        pbase[fp.b_enc_off + lid] = sEp[lid] + sEp[64u + lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    *(threadgroup float4*)(sEp + er * 64u + ec4 * 4u) = acc_db_blk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 64u) {
        float sum = 0.0f;
        for (uint r = 0u; r < 16u; ++r) sum += sEp[r * 64u + lid];
        pbase[fp.b_blk_off + lid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < O) {
        pbase[fp.b_act_off + lid] = acc_db_head;
    } else if (lid == crt_row) {
        pbase[fp.b_crt_off] = acc_db_head;
    }
    if (sub_head == 0u) {
        sEp[e_head * 8u + 0u] = acc_pg;
        sEp[e_head * 8u + 1u] = acc_vf;
        sEp[e_head * 8u + 2u] = acc_ent;
        sEp[e_head * 8u + 3u] = acc_kl;
        sEp[e_head * 8u + 4u] = acc_cf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 5u) {
        float sum = 0.0f;
        for (uint e = 0u; e < 32u; ++e) sum += sEp[e * 8u + lid];
        pbase[fp.padded_params + lid] = sum;
    }
}

// ============================================================================
// "FlashPPO-128" Tiled SRAM-Fused Training Mega-Kernel (H=128, L=1, obs_dim_pad<=64, O<=12)
// 512 threads (16 simdgroups) per TG, M_tile = 32 samples. W_enc/W_blk [128,128] (32 KB fp16)
// no longer fit in SRAM next to activations, so they are streamed straight from the device
// cache via simdgroup_load(device*) while ALL activations + gradients stay in 26.75 KB SRAM:
//   sU0   [32, 128] half (8192 B): Enc pre-SiLU u0, overwritten with d_u0
//   sU1   [32, 128] half (8192 B): Blk0 pre-SiLU u1, overwritten with d_u1 (aliased by sEp_u1)
//   sWork [32, 128] half (8192 B): obs / h0 / h1 (aliased by sEp[16, 128] float)
//   sDAct [32, 20]  half (1280 B), sLog [32, 12] float (1536 B)
// Gradient accumulators stay register-pinned across ALL tiles of the slice (dW_blk 16 tiles/sg,
// dW_enc 8 tiles/sg, dW_head 2 tiles/sg) -> ZERO intermediate activation or gradient DRAM traffic.
// ============================================================================
kernel void flash_ppo_train_h128_f16(
    device const half*          obs          [[buffer(0)]],
    device const void*          actions      [[buffer(1)]],
    device const float*         old_logprobs [[buffer(2)]],
    device const float*         old_values   [[buffer(3)]],
    device const float*         advantages   [[buffer(4)]],
    device const float*         returns      [[buffer(5)]],
    device const uint8_t*       masks        [[buffer(6)]],
    device const uint32_t*      perm         [[buffer(7)]],
    device const half*          weights_f16  [[buffer(8)]],
    device const float*         weights_f32  [[buffer(9)]],
    device const float*         rms_mean     [[buffer(10)]],
    device const float*         rms_inv_std  [[buffer(11)]],
    device const PpoMetricsBuf* metrics      [[buffer(12)]],
    device float*               partials     [[buffer(13)]],
    constant FlashPpoParams&    fp           [[buffer(14)]],
    constant PpoLossParams&     pp           [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lid  [[thread_index_in_threadgroup]]
) {
    constexpr uint HD = 128u;
    constexpr uint NT = 512u;
    uint N = pp.N;
    uint S = fp.num_slices;
    if (tgid >= S) return;

    uint total_tiles = (N + 31u) / 32u;
    uint tiles_per   = (total_tiles + S - 1u) / S;
    uint t_start     = tgid * tiles_per;
    uint t_end       = min(total_tiles, t_start + tiles_per);

    uint sg_m = sgid >> 2; // 0..3: 8 rows of [32, 128] fwd; 32 rows of [128, *] dW
    uint sg_n = sgid & 3u; // 0..3: 32 cols of fwd / dW_blk; 16 cols of dW_enc
    uint hm   = sgid >> 3; // 0..1: 8 rows of [16, 128] head dW
    uint hn   = sgid & 7u; // 0..7: 16 cols of [16, 128] head dW

    threadgroup float4 sU0_4[512];
    threadgroup float4 sU1_4[512];
    threadgroup float4 sWk_4[512];
    threadgroup float4 sDA_4[80];
    threadgroup float  sLog[32 * 12];

    threadgroup half*  sU0    = (threadgroup half*)sU0_4;
    threadgroup half*  sU1    = (threadgroup half*)sU1_4;
    threadgroup half*  sWork  = (threadgroup half*)sWk_4;
    threadgroup float* sEp    = (threadgroup float*)sWk_4; // 8192 B == 16 * 128 * 4
    threadgroup float* sEp_u1 = (threadgroup float*)sU1_4; // 8192 B == 16 * 128 * 4
    threadgroup half*  sDAct  = (threadgroup half*)sDA_4;

    simdgroup_float8x8 acc_dW_blk[4][4];
    simdgroup_float8x8 acc_dW_enc[4][2];
    simdgroup_float8x8 acc_dW_head[2];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) acc_dW_blk[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint j = 0u; j < 2u; ++j) acc_dW_enc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    acc_dW_head[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_dW_head[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float4 acc_db_blk  = float4(0.0f);
    float4 acc_db_enc  = float4(0.0f);
    float  my_acc_db_loop = 0.0f;
    float  my_acc_dg_loop = 0.0f;
    float  acc_db_head = 0.0f;
    float  acc_dls_col = 0.0f;
    float  acc_pg = 0.0f, acc_vf = 0.0f, acc_ent = 0.0f, acc_kl = 0.0f, acc_cf = 0.0f;

    device const half*  W_enc  = weights_f16 + fp.w_enc_off;
    device const float* b_enc  = weights_f32 + fp.b_enc_off;
    device const half*  W_blk  = weights_f16 + fp.w_blk_off;
    device const float* b_blk  = weights_f32 + fp.b_blk_off;
    device const half*  W_act  = weights_f16 + fp.w_act_off;
    device const float* b_act  = weights_f32 + fp.b_act_off;
    device const half*  W_crt  = weights_f16 + fp.w_crt_off;
    device const float* b_crt  = weights_f32 + fp.b_crt_off;
    device const float* log_s  = weights_f32 + fp.log_std_off;

    const float adv_mean    = (pp.normalize_adv != 0u) ? metrics->adv_mean    : 0.0f;
    const float adv_inv_std = (pp.normalize_adv != 0u) ? metrics->adv_inv_std : 1.0f;
    const bool  adv_contig  = fp.adv_contiguous != 0u;
    const uint  K_obs       = fp.obs_dim_pad;
    const uint  K_mma       = (K_obs + 7u) & ~7u;
    const uint  O           = pp.actor_out_dim;
    const uint  R_loop      = max(1u, fp.loop_depth);
    const uint  er          = lid >> 5;  // 0..15
    const uint  ec4         = lid & 31u; // 0..31
    const uint  fq          = lane >> 2;
    const uint  fr_r        = (fq & 4u) + ((lane >> 1) & 3u);
    const uint  fr_c        = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const float4 bv_enc     = *(device const float4*)(b_enc + ec4 * 4u);
    const float4 bv_blk     = *(device const float4*)(b_blk + ec4 * 4u);

    // Stage 3 mapping: 32 samples x 16 threads/sample (8 cols/thread)
    const uint   e_head    = lid >> 4;         // 0..31
    const uint   sub_head  = lid & 15u;        // 0..15
    const uint   d0_head   = sub_head * 8u;    // 0..120
    const ushort base_lane = (ushort)(lane & ~15u);

    const float4 wc0 = float4(*(device const half4*)(W_crt + d0_head + 0u));
    const float4 wc1 = float4(*(device const half4*)(W_crt + d0_head + 4u));
    const float  bc0 = b_crt[0];

    for (uint ti = t_start; ti < t_end; ++ti) {
        uint m0 = ti * 32u;

        // STAGE 1: Encoder Forward -> u0 in sU0, h0 = SiLU(u0) in sWork
        {
            simdgroup_float8x8 acc[4];
            for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint idx = lid; idx < 1024u; idx += NT) {
                uint r  = idx >> 5;
                uint c4 = idx & 31u;
                *(threadgroup half4*)(sWork + r * HD + c4 * 4u) =
                    flash_load_obs4(obs, perm, rms_mean, rms_inv_std, m0 + r, c4 * 4u, N, fp);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < K_mma; kk += 8u) {
                simdgroup_half8x8 af, bf[4];
                simdgroup_load(af, sWork + (sg_m * 8u) * HD + kk, HD);
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(bf[j], W_enc + (size_t)(sg_n * 32u + j * 8u) * K_obs + kk, K_obs, ulong2(0, 0), true);
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[j], af, bf[j], acc[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint q = 0u; q < 2u; ++q) {
                if ((sg_m >> 1) == q) {
                    uint lr = (sg_m & 1u) * 8u;
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_store(acc[j], sEp_u1 + lr * HD + (sg_n * 32u + j * 8u), HD);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float4 u0 = *(threadgroup float4*)(sEp_u1 + er * HD + ec4 * 4u) + bv_enc;
                uint off = (q * 16u + er) * HD + ec4 * 4u;
                *(threadgroup half4*)(sU0   + off) = half4(u0);
                *(threadgroup half4*)(sWork + off) = half4(u0 * flash_sigmoid4(u0));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // STAGE 2: Block 0 Forward -> u1 in sU1 (R=1), or R-pass Looped Residual in sWork
        if (R_loop == 1u) {
            simdgroup_float8x8 acc[4];
            for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint kk = 0u; kk < HD; kk += 8u) {
                simdgroup_half8x8 af, bf[4];
                simdgroup_load(af, sWork + (sg_m * 8u) * HD + kk, HD);
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(bf[j], W_blk + (size_t)(sg_n * 32u + j * 8u) * HD + kk, HD, ulong2(0, 0), true);
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[j], af, bf[j], acc[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint q = 0u; q < 2u; ++q) {
                if ((sg_m >> 1) == q) {
                    uint lr = (sg_m & 1u) * 8u;
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_store(acc[j], sEp + lr * HD + (sg_n * 32u + j * 8u), HD);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float4 u1 = *(threadgroup float4*)(sEp + er * HD + ec4 * 4u) + bv_blk;
                *(threadgroup half4*)(sU1 + (q * 16u + er) * HD + ec4 * 4u) = half4(u1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint q = 0u; q < 2u; ++q) {
                uint off = (q * 16u + er) * HD + ec4 * 4u;
                float4 u1 = float4(*(threadgroup const half4*)(sU1 + off));
                *(threadgroup half4*)(sWork + off) = half4(u1 * flash_sigmoid4(u1));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint r_idx = 0u; r_idx < R_loop; ++r_idx) {
                simdgroup_float8x8 acc[4];
                for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint kk = 0u; kk < HD; kk += 8u) {
                    simdgroup_half8x8 af, bf[4];
                    simdgroup_load(af, sWork + (sg_m * 8u) * HD + kk, HD);
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_blk + (size_t)(sg_n * 32u + j * 8u) * HD + kk, HD, ulong2(0, 0), true);
                    for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[j], af, bf[j], acc[j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                device const float* br = (r_idx == 0u) ? b_blk : (weights_f32 + fp.b_loop_off + (r_idx - 1u) * HD);
                device const float* gr = weights_f32 + fp.g_loop_off + r_idx * HD;
                for (uint j = 0u; j < 4u; ++j) {
                    const uint c   = sg_n * 32u + j * 8u + fr_c;
                    const uint off = (sg_m * 8u + fr_r) * HD + c;
                    float2 u  = float2(half2(reinterpret_cast<thread float2&>(acc[j].thread_elements()))) + float2(br[c], br[c + 1u]);
                    float2 s  = flash_sigmoid2(u);
                    float2 hp = float2(*(threadgroup const half2*)(sWork + off));
                    *(threadgroup half2*)(sWork + off) = half2(hp + float2(gr[c], gr[c + 1u]) * (u * s));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // STAGE 3: Heads Fwd + Inline PPO Loss/Grad + dX*SiLU'(u1) + MMA dW_head
        {
            uint b = m0 + e_head;
            float4 x0 = float4(0.0f), x1 = float4(0.0f);
            if (b < N) {
                threadgroup const half* xe = sWork + e_head * HD + d0_head;
                x0 = float4(*(threadgroup const half4*)(xe + 0u));
                x1 = float4(*(threadgroup const half4*)(xe + 4u));
            }

            float acc_v = dot(x0, wc0) + dot(x1, wc1);
            acc_v += simd_shuffle_xor(acc_v, 1u);
            acc_v += simd_shuffle_xor(acc_v, 2u);
            acc_v += simd_shuffle_xor(acc_v, 4u);
            acc_v += simd_shuffle_xor(acc_v, 8u);
            float val = acc_v + bc0;

            threadgroup float* log_row = sLog + e_head * 12u;
            for (uint a = 0u; a < O; ++a) {
                device const half* wa = W_act + (size_t)a * HD + d0_head;
                float acc_a = dot(x0, float4(*(device const half4*)(wa + 0u)))
                            + dot(x1, float4(*(device const half4*)(wa + 4u)));
                acc_a += simd_shuffle_xor(acc_a, 1u);
                acc_a += simd_shuffle_xor(acc_a, 2u);
                acc_a += simd_shuffle_xor(acc_a, 4u);
                acc_a += simd_shuffle_xor(acc_a, 8u);
                if (sub_head == 0u) log_row[a] = acc_a + b_act[a];
            }

            float d_val = 0.0f;
            threadgroup half* da_row = sDAct + e_head * 20u;
            if (sub_head == 0u) {
                for (uint a = 0u; a < 16u; ++a) da_row[a] = 0.0h;
            }

            if (sub_head == 0u && b < N) {
                uint  src_i    = flash_map_idx(b, perm, fp);
                uint  adv_i    = adv_contig ? b : src_i;
                float clip_c   = pp.clip_coef;
                float v_clip_c = (pp.vf_clip_coef > 0.0f) ? pp.vf_clip_coef : clip_c;
                float vf_c     = pp.vf_coef;
                float ent_c    = pp.ent_coef;
                float adv      = (advantages[adv_i] - adv_mean) * adv_inv_std;

                float pg_l = 0.0f, ent_l = 0.0f, kl_l = 0.0f, cf_l = 0.0f;
                if (mp_is_continuous(pp.action_type)) {
                    uint D = pp.action_branches;
                    bool squashed = (pp.action_type == ACT_CONTINUOUS_TANH);
                    device const float* act_f = (device const float*)actions + (size_t)src_i * D;
                    const float half_log_2pi = 0.9189385332f;
                    float new_lp = 0.0f;
                    for (uint d = 0u; d < D; ++d) {
                        float mu = log_row[d];
                        float ls = clamp(log_s[d], -4.0f, 1.5f);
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
                        log_row[d] = u;
                        new_lp += -0.5f * u * u - ls - half_log_2pi - log_det;
                        ent_l  += ls + 0.5f + half_log_2pi;
                    }
                    float log_ratio = new_lp - old_logprobs[src_i];
                    float ratio = exp(clamp(log_ratio, -20.0f, 20.0f));
                    kl_l = (ratio - 1.0f) - log_ratio;
                    cf_l = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;
                    float pg1 = -adv * ratio;
                    bool pg_clip = fabs(ratio - 1.0f) > clip_c;
                    float pg2 = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
                    pg_l = (pg_clip && pg2 > pg1) ? pg2 : pg1;
                    float g_logp = (pg_clip && pg2 > pg1) ? 0.0f : (-adv * ratio);
                    for (uint d = 0u; d < D; ++d) {
                        float u = log_row[d];
                        float raw_ls = log_s[d];
                        float ls = clamp(raw_ls, -4.0f, 1.5f);
                        da_row[d] = mp_gh(g_logp * u * exp(-ls));
                        log_row[d] = (raw_ls > -4.0f && raw_ls < 1.5f) ? (g_logp * (u * u - 1.0f) - ent_c) : 0.0f;
                    }
                } else {
                    uint K_br = pp.action_branches;
                    device const int32_t* act_i = (device const int32_t*)actions + (size_t)src_i * K_br;
                    float new_lp = 0.0f;
                    uint off = 0u;
                    for (uint br = 0u; br < K_br; ++br) {
                        uint bs = pp.branch_sizes[br];
                        bool any_legal = false;
                        if (pp.use_action_mask != 0u) {
                            for (uint a = 0u; a < bs; ++a)
                                if (masks[(size_t)src_i * O + off + a] != 0u) { any_legal = true; break; }
                        }
                        bool apply_m = (pp.use_action_mask != 0u) && any_legal;
                        float max_l = -1e30f;
                        for (uint a = 0u; a < bs; ++a) {
                            if (!apply_m || masks[(size_t)src_i * O + off + a] != 0u) {
                                max_l = max(max_l, log_row[off + a]);
                            }
                        }
                        float sum_e = 0.0f;
                        for (uint a = 0u; a < bs; ++a) {
                            if (!apply_m || masks[(size_t)src_i * O + off + a] != 0u) {
                                sum_e += exp(log_row[off + a] - max_l);
                            }
                        }
                        float lse = max_l + log(sum_e);
                        float eb = 0.0f;
                        for (uint a = 0u; a < bs; ++a) {
                            if (!apply_m || masks[(size_t)src_i * O + off + a] != 0u) {
                                float lp = log_row[off + a] - lse;
                                log_row[off + a] = lp;
                                eb -= exp(lp) * lp;
                            } else {
                                log_row[off + a] = -1e30f;
                            }
                        }
                        ent_l += eb;
                        new_lp += log_row[off + (uint)act_i[br]];
                        off += bs;
                    }
                    float log_ratio = new_lp - old_logprobs[src_i];
                    float ratio = exp(clamp(log_ratio, -20.0f, 20.0f));
                    kl_l = (ratio - 1.0f) - log_ratio;
                    cf_l = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;
                    float pg1 = -adv * ratio;
                    bool pg_clip = fabs(ratio - 1.0f) > clip_c;
                    float pg2 = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
                    pg_l = (pg_clip && pg2 > pg1) ? pg2 : pg1;
                    float g_logp = (pg_clip && pg2 > pg1) ? 0.0f : (-adv * ratio);
                    off = 0u;
                    for (uint br = 0u; br < K_br; ++br) {
                        uint bs = pp.branch_sizes[br];
                        uint chosen = (uint)act_i[br];
                        float eb = 0.0f;
                        for (uint a = 0u; a < bs; ++a) {
                            float lp = log_row[off + a];
                            if (lp > -1e20f) eb -= exp(lp) * lp;
                        }
                        for (uint a = 0u; a < bs; ++a) {
                            float lp = log_row[off + a];
                            if (lp > -1e20f) {
                                float pr = exp(lp);
                                float ind = (a == chosen) ? 1.0f : 0.0f;
                                da_row[off + a] = mp_gh(g_logp * (ind - pr) + ent_c * pr * (lp + eb));
                            }
                        }
                        off += bs;
                    }
                }

                float old_v = (pp.use_symlog != 0u) ? mp_symlog(old_values[src_i]) : old_values[src_i];
                float ret   = (pp.use_symlog != 0u) ? mp_symlog(returns[adv_i])    : returns[adv_i];
                float v_diff = val - ret;
                float vl_u   = v_diff * v_diff;
                bool v_clip  = fabs(val - old_v) > v_clip_c;
                float vc_d   = (old_v + clamp(val - old_v, -v_clip_c, v_clip_c)) - ret;
                float vl_c   = vc_d * vc_d;
                float vf_l   = 0.5f * ((v_clip && vl_c > vl_u) ? vl_c : vl_u);
                d_val        = (v_clip && vl_c > vl_u) ? 0.0f : (vf_c * v_diff);
                da_row[12]   = mp_gh(d_val);

                acc_pg  += pg_l;
                acc_vf  += vf_l;
                acc_ent += ent_l;
                acc_kl  += kl_l;
                acc_cf  += cf_l;
            } else if (sub_head == 0u && mp_is_continuous(pp.action_type)) {
                for (uint d = 0u; d < O; ++d) log_row[d] = 0.0f;
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
            float dv_b = simd_shuffle(d_val, base_lane);
            float4 dx0 = dv_b * wc0, dx1 = dv_b * wc1;
            for (uint a = 0u; a < O; ++a) {
                float dl_b = float(da_row[a]);
                device const half* wa = W_act + (size_t)a * HD + d0_head;
                dx0 += dl_b * float4(*(device const half4*)(wa + 0u));
                dx1 += dl_b * float4(*(device const half4*)(wa + 4u));
            }

            threadgroup half* u1e = sU1 + e_head * HD + d0_head;
            if (b < N) {
                if (R_loop == 1u) {
                    float4 u1_0 = float4(*(threadgroup const half4*)(u1e + 0u));
                    float4 u1_1 = float4(*(threadgroup const half4*)(u1e + 4u));
                    float4 s0 = flash_sigmoid4(u1_0), s1 = flash_sigmoid4(u1_1);
                    *(threadgroup half4*)(u1e + 0u) = half4(dx0 * s0 * (1.0f + u1_0 * (1.0f - s0)));
                    *(threadgroup half4*)(u1e + 4u) = half4(dx1 * s1 * (1.0f + u1_1 * (1.0f - s1)));
                } else {
                    *(threadgroup half4*)(u1e + 0u) = half4(dx0);
                    *(threadgroup half4*)(u1e + 4u) = half4(dx1);
                }
            } else {
                *(threadgroup half4*)(u1e + 0u) = half4(0.0h);
                *(threadgroup half4*)(u1e + 4u) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lid < 13u) {
                float s = 0.0f;
                for (uint e = 0u; e < 32u; ++e) s += float(sDAct[e * 20u + lid]);
                acc_db_head += s;
            } else if (mp_is_continuous(pp.action_type) && lid >= 16u && lid < 16u + pp.action_branches) {
                uint d = lid - 16u;
                float s = 0.0f;
                for (uint e = 0u; e < 32u; ++e) s += sLog[e * 12u + d];
                acc_dls_col += s;
            }

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 af, bf0, bf1;
                simdgroup_load(af,  sDAct + kk * 20u + hm * 8u, 20u, 0, true);
                simdgroup_load(bf0, sWork + kk * HD + hn * 16u + 0u, HD, 0, false);
                simdgroup_load(bf1, sWork + kk * HD + hn * 16u + 8u, HD, 0, false);
                simdgroup_multiply_accumulate(acc_dW_head[0], af, bf0, acc_dW_head[0]);
                simdgroup_multiply_accumulate(acc_dW_head[1], af, bf1, acc_dW_head[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // STAGE 4: Blk0 Backward (dW_blk register-pinned, dX streams W_blk from device cache)
        if (R_loop == 1u) {
            for (uint q = 0u; q < 2u; ++q) {
                uint off = (q * 16u + er) * HD + ec4 * 4u;
                float4 u0 = float4(*(threadgroup const half4*)(sU0 + off));
                *(threadgroup half4*)(sWork + off) = half4(u0 * flash_sigmoid4(u0));
                acc_db_blk += float4(*(threadgroup const half4*)(sU1 + off));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 af[4], bf[4];
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(af[i], sU1   + kk * HD + (sg_m * 32u + i * 8u), HD, 0, true);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sWork + kk * HD + (sg_n * 32u + j * 8u), HD, 0, false);
                for (uint i = 0u; i < 4u; ++i)
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc_dW_blk[i][j], af[i], bf[j], acc_dW_blk[i][j]);
            }

            simdgroup_float8x8 acc_dx[4];
            for (uint j = 0u; j < 4u; ++j) acc_dx[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < HD; kk += 8u) {
                simdgroup_half8x8 af, bf[4];
                simdgroup_load(af, sU1 + (sg_m * 8u) * HD + kk, HD);
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(bf[j], W_blk + (size_t)kk * HD + (sg_n * 32u + j * 8u), HD);
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc_dx[j], af, bf[j], acc_dx[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint q = 0u; q < 2u; ++q) {
                if ((sg_m >> 1) == q) {
                    uint lr = (sg_m & 1u) * 8u;
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_store(acc_dx[j], sEp + lr * HD + (sg_n * 32u + j * 8u), HD);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint gr  = m0 + q * 16u + er;
                uint off = (q * 16u + er) * HD + ec4 * 4u;
                float4 du0 = float4(0.0f);
                if (gr < N) {
                    float4 dx = *(threadgroup float4*)(sEp + er * HD + ec4 * 4u);
                    float4 u0 = float4(*(threadgroup const half4*)(sU0 + off));
                    float4 s  = flash_sigmoid4(u0);
                    du0 = dx * s * (1.0f + u0 * (1.0f - s));
                }
                *(threadgroup half4*)(sU0 + off) = half4(du0);
                acc_db_enc += du0;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (int ri = int(R_loop) - 1; ri >= 0; --ri) {
                const uint r_idx = uint(ri);
                for (uint q = 0u; q < 2u; ++q) {
                    uint off = (q * 16u + er) * HD + ec4 * 4u;
                    float4 u0 = float4(*(threadgroup const half4*)(sU0 + off));
                    *(threadgroup half4*)(sWork + off) = half4(u0 * flash_sigmoid4(u0));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint k = 0u; k < r_idx; ++k) {
                    simdgroup_float8x8 fw[4];
                    for (uint j = 0u; j < 4u; ++j) fw[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint kk = 0u; kk < HD; kk += 8u) {
                        simdgroup_half8x8 af, bf[4];
                        simdgroup_load(af, sWork + (sg_m * 8u) * HD + kk, HD);
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_load(bf[j], W_blk + (size_t)(sg_n * 32u + j * 8u) * HD + kk, HD, ulong2(0, 0), true);
                        for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(fw[j], af, bf[j], fw[j]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    device const float* bk = (k == 0u) ? b_blk : (weights_f32 + fp.b_loop_off + (k - 1u) * HD);
                    device const float* gk = weights_f32 + fp.g_loop_off + k * HD;
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint c   = sg_n * 32u + j * 8u + fr_c;
                        const uint off = (sg_m * 8u + fr_r) * HD + c;
                        float2 uk = float2(half2(reinterpret_cast<thread float2&>(fw[j].thread_elements()))) + float2(bk[c], bk[c + 1u]);
                        float2 sk = flash_sigmoid2(uk);
                        float2 hp = float2(*(threadgroup const half2*)(sWork + off));
                        *(threadgroup half2*)(sWork + off) = half2(hp + float2(gk[c], gk[c + 1u]) * (uk * sk));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                simdgroup_float8x8 fw_r[4];
                for (uint j = 0u; j < 4u; ++j) fw_r[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint kk = 0u; kk < HD; kk += 8u) {
                    simdgroup_half8x8 af, bf[4];
                    simdgroup_load(af, sWork + (sg_m * 8u) * HD + kk, HD);
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_blk + (size_t)(sg_n * 32u + j * 8u) * HD + kk, HD, ulong2(0, 0), true);
                    for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(fw_r[j], af, bf[j], fw_r[j]);
                }

                device const float* br   = (r_idx == 0u) ? b_blk : (weights_f32 + fp.b_loop_off + (r_idx - 1u) * HD);
                device const float* gr_w = weights_f32 + fp.g_loop_off + r_idx * HD;
                half2 dh_keep[4];
                half2 dg_keep[4];
                for (uint j = 0u; j < 4u; ++j) {
                    const uint row = sg_m * 8u + fr_r;
                    const uint c   = sg_n * 32u + j * 8u + fr_c;
                    const uint off = row * HD + c;
                    if (m0 + row < N) {
                        half2  dhh = *(threadgroup const half2*)(sU1 + off);
                        float2 dh  = float2(dhh);
                        float2 ur  = float2(half2(reinterpret_cast<thread float2&>(fw_r[j].thread_elements()))) + float2(br[c], br[c + 1u]);
                        float2 sr  = flash_sigmoid2(ur);
                        float2 silu_u = ur * sr;
                        float2 dsilu  = sr * (1.0f + ur * (1.0f - sr));
                        dh_keep[j] = dhh;
                        dg_keep[j] = half2(dh * silu_u);
                        *(threadgroup half2*)(sU1 + off) = half2(dh * float2(gr_w[c], gr_w[c + 1u]) * dsilu);
                    } else {
                        dh_keep[j] = half2(0.0h);
                        dg_keep[j] = half2(0.0h);
                        *(threadgroup half2*)(sU1 + off) = half2(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if ((lid >> 7) == r_idx) {
                    uint col = lid & 127u;
                    float sb = 0.0f;
                    for (uint rw = 0u; rw < 32u; ++rw) sb += float(sU1[rw * HD + col]);
                    my_acc_db_loop += sb;
                }

                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af[4], bf[4];
                    for (uint i = 0u; i < 4u; ++i) simdgroup_load(af[i], sU1   + kk * HD + (sg_m * 32u + i * 8u), HD, 0, true);
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sWork + kk * HD + (sg_n * 32u + j * 8u), HD, 0, false);
                    for (uint i = 0u; i < 4u; ++i)
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc_dW_blk[i][j], af[i], bf[j], acc_dW_blk[i][j]);
                }

                simdgroup_float8x8 acc_dx[4];
                for (uint j = 0u; j < 4u; ++j) acc_dx[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint kk = 0u; kk < HD; kk += 8u) {
                    simdgroup_half8x8 af, bf[4];
                    simdgroup_load(af, sU1 + (sg_m * 8u) * HD + kk, HD);
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_blk + (size_t)kk * HD + (sg_n * 32u + j * 8u), HD);
                    for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc_dx[j], af, bf[j], acc_dx[j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint j = 0u; j < 4u; ++j) {
                    const uint row = sg_m * 8u + fr_r;
                    const uint c   = sg_n * 32u + j * 8u + fr_c;
                    const uint off = row * HD + c;
                    *(threadgroup half2*)(sWork + off) = dg_keep[j];
                    float2 dh_prev = (m0 + row < N)
                        ? (float2(dh_keep[j]) + reinterpret_cast<thread float2&>(acc_dx[j].thread_elements()))
                        : float2(0.0f);
                    if (r_idx > 0u) {
                        *(threadgroup half2*)(sU1 + off) = half2(dh_prev);
                    } else {
                        float2 u0  = float2(*(threadgroup const half2*)(sU0 + off));
                        float2 s0  = flash_sigmoid2(u0);
                        float2 du0 = (m0 + row < N) ? (dh_prev * s0 * (1.0f + u0 * (1.0f - s0))) : float2(0.0f);
                        *(threadgroup half2*)(sU0 + off) = half2(du0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (r_idx == 0u) {
                    for (uint q = 0u; q < 2u; ++q) {
                        uint off = (q * 16u + er) * HD + ec4 * 4u;
                        acc_db_enc += float4(*(threadgroup const half4*)(sU0 + off));
                    }
                }
                if ((lid >> 7) == r_idx) {
                    uint col = lid & 127u;
                    float sg = 0.0f;
                    for (uint rw = 0u; rw < 32u; ++rw) sg += float(sWork[rw * HD + col]);
                    my_acc_dg_loop += sg;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // STAGE 5: Encoder dW_enc += sU0(d_u0)^T @ obs
        {
            for (uint idx = lid; idx < 1024u; idx += NT) {
                uint r  = idx >> 5;
                uint c4 = idx & 31u;
                *(threadgroup half4*)(sWork + r * HD + c4 * 4u) =
                    flash_load_obs4(obs, perm, rms_mean, rms_inv_std, m0 + r, c4 * 4u, N, fp);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_n * 16u < K_obs) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 af[4], bf[2];
                    for (uint i = 0u; i < 4u; ++i) simdgroup_load(af[i], sU0   + kk * HD + (sg_m * 32u + i * 8u), HD, 0, true);
                    for (uint j = 0u; j < 2u; ++j) simdgroup_load(bf[j], sWork + kk * HD + (sg_n * 16u + j * 8u), HD, 0, false);
                    for (uint i = 0u; i < 4u; ++i)
                        for (uint j = 0u; j < 2u; ++j)
                            simdgroup_multiply_accumulate(acc_dW_enc[i][j], af[i], bf[j], acc_dW_enc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // FINAL SLICE FLUSH (ONCE per TG)
    const uint slice_stride = fp.padded_params + 8u;
    device float* pbase = partials + (size_t)tgid * slice_stride;
    for (uint idx = lid; idx < slice_stride; idx += NT) pbase[idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Flush acc_dW_enc [128, K_obs] in 16-row passes
    for (uint q = 0u; q < 4u; ++q) {
        for (uint sub = 0u; sub < 2u; ++sub) {
            if (sg_m == q) {
                for (uint ii = 0u; ii < 2u; ++ii)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_store(acc_dW_enc[sub * 2u + ii][j], sEp + (ii * 8u) * HD + (sg_n * 16u + j * 8u), HD);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint gc = ec4 * 4u;
            if (gc < K_obs) {
                *(device float4*)(pbase + fp.w_enc_off + (size_t)(q * 32u + sub * 16u + er) * K_obs + gc) =
                    *(threadgroup float4*)(sEp + er * HD + gc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. Flush acc_dW_blk [128, 128] in 16-row passes
    for (uint q = 0u; q < 4u; ++q) {
        for (uint sub = 0u; sub < 2u; ++sub) {
            if (sg_m == q) {
                for (uint ii = 0u; ii < 2u; ++ii)
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_store(acc_dW_blk[sub * 2u + ii][j], sEp + (ii * 8u) * HD + (sg_n * 32u + j * 8u), HD);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            *(device float4*)(pbase + fp.w_blk_off + (size_t)(q * 32u + sub * 16u + er) * HD + ec4 * 4u) =
                *(threadgroup float4*)(sEp + er * HD + ec4 * 4u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 3. Flush acc_dW_head [16, 128] -> dW_actor [O, 128] + dW_critic (row 12)
    simdgroup_store(acc_dW_head[0], sEp + (hm * 8u) * HD + hn * 16u + 0u, HD);
    simdgroup_store(acc_dW_head[1], sEp + (hm * 8u) * HD + hn * 16u + 8u, HD);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (er < O) {
        *(device float4*)(pbase + fp.w_act_off + (size_t)er * HD + ec4 * 4u) =
            *(threadgroup float4*)(sEp + er * HD + ec4 * 4u);
    } else if (er == 12u) {
        *(device float4*)(pbase + fp.w_crt_off + ec4 * 4u) =
            *(threadgroup float4*)(sEp + 12u * HD + ec4 * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Reduce acc_db_enc [128] & acc_db_blk [128]
    *(threadgroup float4*)(sEp + er * HD + ec4 * 4u) = acc_db_enc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < HD) {
        float sum = 0.0f;
        for (uint r = 0u; r < 16u; ++r) sum += sEp[r * HD + lid];
        pbase[fp.b_enc_off + lid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (R_loop == 1u) {
        *(threadgroup float4*)(sEp + er * HD + ec4 * 4u) = acc_db_blk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < HD) {
            float sum = 0.0f;
            for (uint r = 0u; r < 16u; ++r) sum += sEp[r * HD + lid];
            pbase[fp.b_blk_off + lid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        uint r_own = lid >> 7;
        uint c_own = lid & 127u;
        if (r_own < R_loop) {
            if (r_own == 0u) pbase[fp.b_blk_off + c_own] = my_acc_db_loop;
            else             pbase[fp.b_loop_off + (r_own - 1u) * HD + c_own] = my_acc_db_loop;
            pbase[fp.g_loop_off + r_own * HD + c_own] = my_acc_dg_loop;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Head biases, d_log_std, metrics
    if (lid < O) {
        pbase[fp.b_act_off + lid] = acc_db_head;
    } else if (lid == 12u) {
        pbase[fp.b_crt_off] = acc_db_head;
    } else if (mp_is_continuous(pp.action_type) && lid >= 16u && lid < 16u + pp.action_branches) {
        pbase[fp.log_std_off + (lid - 16u)] = acc_dls_col;
    }
    if (sub_head == 0u) {
        sEp[e_head * 8u + 0u] = acc_pg;
        sEp[e_head * 8u + 1u] = acc_vf;
        sEp[e_head * 8u + 2u] = acc_ent;
        sEp[e_head * 8u + 3u] = acc_kl;
        sEp[e_head * 8u + 4u] = acc_cf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 5u) {
        float sum = 0.0f;
        for (uint e = 0u; e < 32u; ++e) sum += sEp[e * 8u + lid];
        pbase[fp.padded_params + lid] = sum;
    }
}


kernel void flash_ppo_reduce(
    device const float*     partials [[buffer(0)]],
    device float*           grads    [[buffer(1)]],
    device PpoMetricsBuf*   metrics  [[buffer(2)]],
    constant FlashPpoParams& fp      [[buffer(3)]],
    constant PpoLossParams&  pp      [[buffer(4)]],
    device const float*     cpu_row  [[buffer(5)]],  // CpuPpo's partial row, read when fp.cpu_slices != 0
    uint tid [[thread_position_in_grid]]
) {
    uint P = fp.padded_params;
    uint stride = P + 8u;
    uint S = fp.num_slices;
    bool cpu = fp.cpu_slices != 0u;
    float inv_N = 1.0f / (float)pp.N;
    if (tid < P) {
        float sum = 0.0f;
        for (uint s = 0u; s < S; ++s) sum += partials[(size_t)s * stride + tid];
        if (cpu) sum += cpu_row[tid];
        grads[tid] = sum * inv_N;
    } else if (tid == P) {
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f, m4 = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            size_t b = (size_t)s * stride + P;
            m0 += partials[b + 0u];
            m1 += partials[b + 1u];
            m2 += partials[b + 2u];
            m3 += partials[b + 3u];
            m4 += partials[b + 4u];
        }
        if (cpu) {
            m0 += cpu_row[P + 0u];
            m1 += cpu_row[P + 1u];
            m2 += cpu_row[P + 2u];
            m3 += cpu_row[P + 3u];
            m4 += cpu_row[P + 4u];
        }
        metrics->pg_loss   = m0 * inv_N;
        metrics->vf_loss   = m1 * inv_N;
        metrics->ent_loss  = m2 * inv_N;
        metrics->approx_kl = m3 * inv_N;
        metrics->clipfrac  = m4 * inv_N;
    }
}

// Fused FlashPPO slice reduction + global L2 gradient-norm partial reduction (1 pass over grads instead of 2!).
// Launches G = min(128, max(1, (P + 255) / 256)) threadgroups of 256 threads; TG 0 zeros partial_norm[G..127]
// and reduces all 5 PPO loss metrics in parallel across lanes 0..4.
kernel void flash_ppo_reduce_and_norm(
    device const float*      partials     [[buffer(0)]],
    device float*            grads        [[buffer(1)]],
    device PpoMetricsBuf*    metrics      [[buffer(2)]],
    constant FlashPpoParams& fp           [[buffer(3)]],
    constant PpoLossParams&  pp           [[buffer(4)]],
    device const float*      cpu_row      [[buffer(5)]],
    device float*            partial_norm [[buffer(6)]],
    uint gid  [[threadgroup_position_in_grid]],
    uint lid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint num_groups [[threadgroups_per_grid]]
) {
    const uint  P      = fp.padded_params;
    const uint  stride = P + 8u;
    const uint  S      = fp.num_slices;
    const bool  cpu    = fp.cpu_slices != 0u;
    const float inv_N  = 1.0f / float(pp.N);

    float sq = 0.0f;
    for (uint idx = gid * 256u + lid; idx < P; idx += num_groups * 256u) {
        float sum = 0.0f;
        for (uint s = 0u; s < S; ++s) sum += partials[(size_t)s * stride + idx];
        if (cpu) sum += cpu_row[idx];
        const float g = sum * inv_N;
        grads[idx] = g;
        sq += g * g;
    }

    const float sg_sq = simd_sum(sq);
    threadgroup float s_sg[8];
    if (lane == 0u) s_sg[sgid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float tg_sq = 0.0f;
        #pragma unroll
        for (uint w = 0u; w < 8u; ++w) tg_sq += s_sg[w];
        partial_norm[gid] = tg_sq;
    }
    if (gid == 0u) {
        if (lid >= num_groups && lid < 128u) {
            partial_norm[lid] = 0.0f;
        }
        if (lid < 5u) {
            float msum = 0.0f;
            for (uint s = 0u; s < S; ++s) msum += partials[(size_t)s * stride + P + lid];
            if (cpu) msum += cpu_row[P + lid];
            const float mv = msum * inv_N;
            if (lid == 0u)      metrics->pg_loss   = mv;
            else if (lid == 1u) metrics->vf_loss   = mv;
            else if (lid == 2u) metrics->ent_loss  = mv;
            else if (lid == 3u) metrics->approx_kl = mv;
            else                metrics->clipfrac  = mv;
        }
    }
}

// ============================================================================
// Native GPU Random Network Distillation (RND) Intrinsic Curiosity Kernels
// ============================================================================
kernel void rnd_mse_err_and_grad_f16(
    device const float*  targ_out [[buffer(0)]], // [N, 32]
    device const float*  pred_out [[buffer(1)]], // [N, 32]
    device float*        raw_err  [[buffer(2)]], // [N]
    device half*         d_pred   [[buffer(3)]], // [N, 32]
    constant RndParams&  p        [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.N) return;
    uint D = p.out_dim;
    float inv_d = 1.0f / float(D);
    device const float* tr = targ_out + (size_t)tid * D;
    device const float* pr = pred_out + (size_t)tid * D;
    device half*        dp = d_pred   + (size_t)tid * D;
    float sq = 0.0f;
    for (uint k = 0u; k < D; ++k) {
        float diff = pr[k] - tr[k];
        sq += diff * diff;
        dp[k] = half(diff * inv_d);
    }
    raw_err[tid] = sq * inv_d;
}

kernel void rnd_rms_p1(
    device const float* raw_err  [[buffer(0)]],
    device float*       partials [[buffer(1)]], // [64 * 3]
    constant RndParams& p        [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint num_groups [[threadgroups_per_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float sn[256], sm[256], sm2[256];
    float n = 0.0f, m = 0.0f, m2 = 0.0f;
    uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < p.N; i += stride) {
        float x = raw_err[i];
        n += 1.0f;
        float d = x - m;
        m += d / n;
        m2 += d * (x - m);
    }
    sn[lid] = n; sm[lid] = m; sm2[lid] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s && sn[lid + s] > 0.0f) {
            float nA = sn[lid], nB = sn[lid + s];
            float tot = nA + nB;
            float dl = sm[lid + s] - sm[lid];
            sm[lid]  = (nA > 0.0f) ? (sm[lid] + dl * (nB / tot)) : sm[lid + s];
            sm2[lid] = (nA > 0.0f) ? (sm2[lid] + sm2[lid + s] + dl * dl * (nA * nB / tot)) : sm2[lid + s];
            sn[lid]  = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        partials[gid * 3u + 0u] = sn[0];
        partials[gid * 3u + 1u] = sm[0];
        partials[gid * 3u + 2u] = sm2[0];
    }
}

kernel void rnd_rms_p2(
    device const float* partials  [[buffer(0)]],
    device float*       rms_state [[buffer(1)]], // [count, mean, m2, inv_std]
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float sn[64], sm[64], sm2[64];
    sn[lid]  = partials[lid * 3u + 0u];
    sm[lid]  = partials[lid * 3u + 1u];
    sm2[lid] = partials[lid * 3u + 2u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s && sn[lid + s] > 0.0f) {
            float nA = sn[lid], nB = sn[lid + s];
            float tot = nA + nB;
            float dl = sm[lid + s] - sm[lid];
            sm[lid]  = (nA > 0.0f) ? (sm[lid] + dl * (nB / tot)) : sm[lid + s];
            sm2[lid] = (nA > 0.0f) ? (sm2[lid] + sm2[lid + s] + dl * dl * (nA * nB / tot)) : sm2[lid + s];
            sn[lid]  = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u && sn[0] > 0.0f) {
        float old_n  = rms_state[0];
        float old_m  = rms_state[1];
        float old_m2 = rms_state[2];
        float new_n  = old_n + sn[0];
        float dl     = sm[0] - old_m;
        float new_m  = (old_n > 0.0f) ? (old_m + dl * (sn[0] / new_n)) : sm[0];
        float new_m2 = (old_n > 0.0f) ? (old_m2 + sm2[0] + dl * dl * (old_n * sn[0] / new_n)) : sm2[0];
        rms_state[0] = new_n;
        rms_state[1] = new_m;
        rms_state[2] = new_m2;
        float var    = new_m2 / max(new_n, 1.0f);
        rms_state[3] = 1.0f / sqrt(var + 1e-4f);
    }
}

kernel void rnd_apply_bonus(
    device const float* raw_err   [[buffer(0)]],
    device const float* rms_state [[buffer(1)]],
    device float*       rewards   [[buffer(2)]],
    constant RndParams& p         [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.N) return;
    float r_int = clamp(raw_err[tid] * rms_state[3], 0.0f, p.clip_val);
    rewards[tid] += p.rnd_coef * r_int;
}

// ============================================================================
// Native Off-Policy GPU FastTD3 Kernels (Zero-MPS Simdgroup FP16 Pipeline)
// ============================================================================
static inline float td3_randn(thread Pcg32* rng) {
    float u1 = max(pcg32_uniform(rng), 1e-7f);
    float u2 = pcg32_uniform(rng);
    return sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);
}

kernel void td3_actor_explore_f16(
    device const float*  act_raw [[buffer(0)]], // [B, act_pad]
    device Pcg32*        rngs    [[buffer(1)]], // [B]
    device float*        actions [[buffer(2)]], // [B, act_dim]
    constant Td3Params&  p       [[buffer(3)]],
    uint b [[thread_position_in_grid]]
) {
    if (b >= p.B) return;
    uint D = p.act_dim;
    uint D_pad = (D + 3u) & ~3u;
    Pcg32 rng = rngs[b];
    device const float* raw = act_raw + (size_t)b * D_pad;
    device float*       out = actions + (size_t)b * D;
    for (uint d = 0u; d < D; ++d) {
        float a;
        if (p.explore_noise < 0.0f) {
            a = pcg32_uniform(&rng) * 2.0f - 1.0f; // uniform warmup exploration
        } else {
            a = tanh(raw[d]) + p.explore_noise * td3_randn(&rng);
            a = clamp(a, -1.0f, 1.0f);
        }
        out[d] = a;
    }
    rngs[b] = rng;
}

kernel void td3_replay_push_f16(
    device const half*   cur_obs  [[buffer(0)]], // [B, obs_dim_pad]
    device const half*   next_obs [[buffer(1)]], // [B, obs_dim_pad]
    device const float*  actions  [[buffer(2)]], // [B, act_dim]
    device const float*  rewards  [[buffer(3)]], // [B]
    device const float*  dones    [[buffer(4)]], // [B]
    device half*         rb_obs   [[buffer(5)]], // [cap, obs_dim_pad]
    device half*         rb_nobs  [[buffer(6)]], // [cap, obs_dim_pad]
    device float*        rb_act   [[buffer(7)]], // [cap, act_dim]
    device float*        rb_rew   [[buffer(8)]], // [cap]
    device float*        rb_done  [[buffer(9)]], // [cap]
    constant Td3Params&  p        [[buffer(10)]],
    uint b [[thread_position_in_grid]]
) {
    if (b >= p.B) return;
    uint slot = (p.write_pos + b) % p.replay_cap;
    uint op = p.obs_dim_pad;
    uint D  = p.act_dim;
    device const half4* co4 = (device const half4*)(cur_obs  + (size_t)b * op);
    device const half4* no4 = (device const half4*)(next_obs + (size_t)b * op);
    device half4*       do4 = (device half4*)(rb_obs  + (size_t)slot * op);
    device half4*       dn4 = (device half4*)(rb_nobs + (size_t)slot * op);
    for (uint k = 0u; k < (op >> 2u); ++k) {
        do4[k] = co4[k];
        dn4[k] = no4[k];
    }
    for (uint d = 0u; d < D; ++d) rb_act[(size_t)slot * D + d] = actions[(size_t)b * D + d];
    rb_rew[slot]  = rewards[b];
    rb_done[slot] = dones[b];
}

kernel void td3_replay_sample_f16(
    device const half*   rb_obs   [[buffer(0)]],
    device const half*   rb_nobs  [[buffer(1)]],
    device const float*  rb_act   [[buffer(2)]],
    device const float*  rb_rew   [[buffer(3)]],
    device const float*  rb_done  [[buffer(4)]],
    device const float*  rms_m    [[buffer(5)]],
    device const float*  rms_is   [[buffer(6)]],
    device half*         b_obs    [[buffer(7)]], // [N, obs_dim_pad]
    device half*         b_nobs   [[buffer(8)]], // [N, obs_dim_pad]
    device half*         b_sa     [[buffer(9)]], // [N, sa_pad]
    device float*        b_rew    [[buffer(10)]],
    device float*        b_done   [[buffer(11)]],
    constant Td3Params&  p        [[buffer(12)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.N) return;
    Pcg32 rng;
    pcg32_seed(&rng, (uint64_t)p.seed_step * 6364136223846793005ULL + (uint64_t)i * 1442695040888963407ULL + 17ULL,
               ((uint64_t)i << 1u) | 1ULL);
    uint idx = pcg32_next(&rng) % p.cur_size;
    uint od = p.obs_dim;
    uint op = p.obs_dim_pad;
    uint D  = p.act_dim;
    uint sp = p.sa_pad;

    device const half* so = rb_obs  + (size_t)idx * op;
    device const half* sn = rb_nobs + (size_t)idx * op;
    device half*       bo = b_obs   + (size_t)i * op;
    device half*       bn = b_nobs  + (size_t)i * op;
    device half*       sa = b_sa    + (size_t)i * sp;

    for (uint d = 0u; d < op; ++d) {
        if (d < od) {
            float vo = float(so[d]);
            float vn = float(sn[d]);
            if (p.use_obs_rms != 0u) {
                vo = clamp((vo - rms_m[d]) * rms_is[d], -10.0f, 10.0f);
                vn = clamp((vn - rms_m[d]) * rms_is[d], -10.0f, 10.0f);
            }
            half ho = half(vo);
            bo[d] = ho;
            bn[d] = half(vn);
            sa[d] = ho;
        } else {
            bo[d] = 0.0h;
            bn[d] = 0.0h;
        }
    }
    for (uint d = 0u; d < D; ++d) {
        sa[od + d] = half(rb_act[(size_t)idx * D + d]);
    }
    for (uint d = od + D; d < sp; ++d) sa[d] = 0.0h;
    b_rew[i]  = rb_rew[idx];
    b_done[i] = rb_done[idx];
}

kernel void td3_target_sa_pack_f16(
    device const half*   b_nobs   [[buffer(0)]], // [N, obs_dim_pad]
    device const float*  targ_raw [[buffer(1)]], // [N, act_pad]
    device half*         b_nsa    [[buffer(2)]], // [N, sa_pad]
    constant Td3Params&  p        [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.N) return;
    Pcg32 rng;
    pcg32_seed(&rng, (uint64_t)p.seed_step * 2862933555777941757ULL + (uint64_t)i * 3037000493ULL + 99ULL,
               ((uint64_t)i << 1u) | 3ULL);
    uint od = p.obs_dim;
    uint op = p.obs_dim_pad;
    uint D  = p.act_dim;
    uint D_pad = (D + 3u) & ~3u;
    uint sp = p.sa_pad;

    device const half*  bn  = b_nobs   + (size_t)i * op;
    device const float* raw = targ_raw + (size_t)i * D_pad;
    device half*        nsa = b_nsa    + (size_t)i * sp;

    for (uint d = 0u; d < od; ++d) nsa[d] = bn[d];
    for (uint d = 0u; d < D; ++d) {
        float eps = clamp(p.policy_noise * td3_randn(&rng), -p.noise_clip, p.noise_clip);
        float a   = clamp(tanh(raw[d]) + eps, -1.0f, 1.0f);
        nsa[od + d] = half(a);
    }
    for (uint d = od + D; d < sp; ++d) nsa[d] = 0.0h;
}

kernel void td3_critic_loss_grad_f16(
    device const float*  q1      [[buffer(0)]], // [N]
    device const float*  q2      [[buffer(1)]], // [N]
    device const float*  tq1     [[buffer(2)]], // [N]
    device const float*  tq2     [[buffer(3)]], // [N]
    device const float*  rew     [[buffer(4)]], // [N]
    device const float*  done    [[buffer(5)]], // [N]
    device half*         dq1     [[buffer(6)]], // [N, 2]
    device half*         dq2     [[buffer(7)]], // [N, 2]
    device float*        stats   [[buffer(8)]], // [2]: atomic-free via TG0 or small reduction
    constant Td3Params&  p       [[buffer(9)]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    // Launched with 1 TG of 256 threads (N <= 4096 -> <16 iters/thread, exact stats reduction!)
    threadgroup float sloss[256], sqval[256];
    float lsum = 0.0f, qsum = 0.0f;
    for (uint i = lid; i < p.N; i += tg_size) {
        float target = rew[i] + p.gamma * (1.0f - done[i]) * min(tq1[i], tq2[i]);
        float e1 = q1[i] - target;
        float e2 = q2[i] - target;
        dq1[i * 2u + 0u] = half(e1);
        dq1[i * 2u + 1u] = 0.0h;
        dq2[i * 2u + 0u] = half(e2);
        dq2[i * 2u + 1u] = 0.0h;
        lsum += 0.5f * (e1 * e1 + e2 * e2);
        qsum += 0.5f * (q1[i] + q2[i]);
    }
    sloss[lid] = lsum;
    sqval[lid] = qsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) { sloss[lid] += sloss[lid + s]; sqval[lid] += sqval[lid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u && stats) {
        stats[0] = sloss[0] * p.inv_batch;
        stats[1] = sqval[0] * p.inv_batch;
    }
}

kernel void td3_actor_sa_pack_f16(
    device const half*   b_obs   [[buffer(0)]], // [N, obs_dim_pad]
    device const float*  act_raw [[buffer(1)]], // [N, act_pad]
    device half*         b_sa    [[buffer(2)]], // [N, sa_pad]
    device half*         dq_neg1 [[buffer(3)]], // [N, 2]: writes (-1.0h, 0.0h) for -Q1 backprop!
    constant Td3Params&  p       [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.N) return;
    uint od = p.obs_dim;
    uint op = p.obs_dim_pad;
    uint D  = p.act_dim;
    uint D_pad = (D + 3u) & ~3u;
    uint sp = p.sa_pad;

    device const half*  bo  = b_obs   + (size_t)i * op;
    device const float* raw = act_raw + (size_t)i * D_pad;
    device half*        sa  = b_sa    + (size_t)i * sp;

    for (uint d = 0u; d < od; ++d) sa[d] = bo[d];
    for (uint d = 0u; d < D; ++d)  sa[od + d] = half(tanh(raw[d]));
    for (uint d = od + D; d < sp; ++d) sa[d] = 0.0h;
    dq_neg1[i * 2u + 0u] = half(-1.0h);
    dq_neg1[i * 2u + 1u] = 0.0h;
}

kernel void td3_actor_grad_from_dsa_f16(
    device const half*   d_sa      [[buffer(0)]], // [N, sa_pad]
    device const float*  act_raw   [[buffer(1)]], // [N, act_pad]
    device half*         d_act_raw [[buffer(2)]], // [N, act_pad]
    constant Td3Params&  p         [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.N) return;
    uint od = p.obs_dim;
    uint D  = p.act_dim;
    uint D_pad = (D + 3u) & ~3u;
    uint sp = p.sa_pad;

    device const half*  ds  = d_sa      + (size_t)i * sp + od;
    device const float* raw = act_raw   + (size_t)i * D_pad;
    device half*        out = d_act_raw + (size_t)i * D_pad;

    for (uint d = 0u; d < D; ++d) {
        float r = raw[d];
        float t = tanh(r);
        out[d] = half(float(ds[d]) * (1.0f - t * t) + p.pre_act_reg * r);
    }
    for (uint d = D; d < D_pad; ++d) out[d] = 0.0h;
}

kernel void td3_polyak_update_f16(
    device const float* src_f32  [[buffer(0)]],
    device float*       targ_f32 [[buffer(1)]],
    device half*        targ_f16 [[buffer(2)]],
    constant Td3Params& p        [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.N) return;
    float w = (1.0f - p.tau) * targ_f32[i] + p.tau * src_f32[i];
    targ_f32[i] = w;
    targ_f16[i] = half(w);
}
