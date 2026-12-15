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
// Sequence-Preserving Minibatch Gather (FP32, FP16, and FP32->FP16 Padded)
// ============================================================================
kernel void gather_minibatch_obs(
    device const float*    obs_src [[buffer(0)]],
    device const uint32_t* perm    [[buffer(1)]],
    device float*          obs_dst [[buffer(2)]],
    constant GatherParams& p       [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = p.T * p.MB * p.obs_dim_pad;
    if (tid >= total) return;
    uint d = tid % p.obs_dim_pad;
    uint tmp = tid / p.obs_dim_pad;
    uint mb = tmp % p.MB;
    uint t = tmp / p.MB;
    uint src_b = perm[p.mb_offset + mb];
    obs_dst[tid] = (d < p.obs_dim) ? obs_src[(t * p.B_total + src_b) * p.obs_dim + d] : 0.0f;
}

kernel void gather_minibatch_obs_f16(
    device const half4*    obs_src [[buffer(0)]], // [T+1, B_total, obs_dim_pad/4]
    device const uint32_t* perm    [[buffer(1)]],
    device half4*          obs_dst [[buffer(2)]], // [T, MB, obs_dim_pad/4]
    constant GatherParams& p       [[buffer(3)]],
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
    obs_dst[tid] = obs_src[(t * p.B_total + src_b) * D4 + d4];
}

kernel void gather_minibatch_obs_f32_to_f16(
    device const float*    obs_src [[buffer(0)]], // [T+1, B_total, obs_dim]
    device const uint32_t* perm    [[buffer(1)]],
    device half*           obs_dst [[buffer(2)]], // [T, MB, obs_dim_pad]
    constant GatherParams& p       [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = p.T * p.MB * p.obs_dim_pad;
    if (tid >= total) return;
    uint d = tid % p.obs_dim_pad;
    uint tmp = tid / p.obs_dim_pad;
    uint mb = tmp % p.MB;
    uint t = tmp / p.MB;
    uint src_b = perm[p.mb_offset + mb];
    obs_dst[tid] = (d < p.obs_dim) ? half(obs_src[(t * p.B_total + src_b) * p.obs_dim + d]) : half(0.0h);
}

kernel void gather_minibatch_scalars(
    device const int32_t*  act_src [[buffer(0)]],
    device const float*    lp_src  [[buffer(1)]],
    device const float*    val_src [[buffer(2)]],
    device const float*    dn_src  [[buffer(3)]],
    device const float*    adv_src [[buffer(4)]],
    device const float*    ret_src [[buffer(5)]],
    device const uint32_t* perm    [[buffer(6)]],
    device int32_t*        act_dst [[buffer(7)]],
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
    act_dst[tid] = act_src[src_idx];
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
    device const half4*    h0_src [[buffer(0)]], // [L, B_total, H/4]
    device const uint32_t* perm   [[buffer(1)]],
    device half4*          h0_dst [[buffer(2)]], // [L, MB, H/4]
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

// ============================================================================
// Parallel Welford Advantage Normalization (Mean & Inv-Std) — Always FP32
// ============================================================================
struct WelfordTriplet {
    float n;
    float mean;
    float m2;
};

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
    threadgroup float s_n[256];
    threadgroup float s_m[256];
    threadgroup float s_m2[256];

    WelfordTriplet w = {0.0f, 0.0f, 0.0f};
    uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < p.N; i += stride) {
        float x = adv[i];
        w.n += 1.0f;
        float delta = x - w.mean;
        w.mean += delta / w.n;
        float delta2 = x - w.mean;
        w.m2 += delta * delta2;
    }

    s_n[lid] = w.n;
    s_m[lid] = w.mean;
    s_m2[lid] = w.m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            WelfordTriplet a = {s_n[lid], s_m[lid], s_m2[lid]};
            WelfordTriplet b = {s_n[lid + s], s_m[lid + s], s_m2[lid + s]};
            WelfordTriplet c = welford_merge(a, b);
            s_n[lid] = c.n;
            s_m[lid] = c.mean;
            s_m2[lid] = c.m2;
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
    threadgroup float s_n[64];
    threadgroup float s_m[64];
    threadgroup float s_m2[64];

    s_n[lid]  = partials[lid * 3u + 0u];
    s_m[lid]  = partials[lid * 3u + 1u];
    s_m2[lid] = partials[lid * 3u + 2u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) {
            WelfordTriplet a = {s_n[lid], s_m[lid], s_m2[lid]};
            WelfordTriplet b = {s_n[lid + s], s_m[lid + s], s_m2[lid + s]};
            WelfordTriplet c = welford_merge(a, b);
            s_n[lid] = c.n;
            s_m[lid] = c.mean;
            s_m2[lid] = c.m2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0u) {
        if (p.normalize_adv != 0u && s_n[0] > 1.0f) {
            float var = s_m2[0] / s_n[0];
            metrics->adv_mean = s_m[0];
            metrics->adv_inv_std = 1.0f / (sqrt(var) + 1e-8f);
        } else {
            metrics->adv_mean = 0.0f;
            metrics->adv_inv_std = 1.0f;
        }
    }
}

// ============================================================================
// Fused PPO Clipped Loss + Analytical Gradients (FP32 & O(1)-Scaled FP16)
// ============================================================================
kernel void ppo_loss_grad_p1(
    device const float*         logits       [[buffer(0)]],
    device const float*         values       [[buffer(1)]],
    device const int32_t*       actions      [[buffer(2)]],
    device const float*         old_logprobs [[buffer(3)]],
    device const float*         old_values   [[buffer(4)]],
    device const float*         advantages   [[buffer(5)]],
    device const float*         returns      [[buffer(6)]],
    device const PpoMetricsBuf* metrics      [[buffer(7)]],
    device float*               d_logits     [[buffer(8)]],
    device float*               d_values     [[buffer(9)]],
    device float*               partial_m    [[buffer(10)]],
    constant PpoLossParams&     p            [[buffer(11)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint num_groups [[threadgroups_per_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_pg[256];
    threadgroup float s_vf[256];
    threadgroup float s_ent[256];
    threadgroup float s_kl[256];
    threadgroup float s_cf[256];

    float acc_pg = 0.0f, acc_vf = 0.0f, acc_ent = 0.0f, acc_kl = 0.0f, acc_cf = 0.0f;

    uint N = p.N;
    uint A = p.A;
    float gscale = p.grad_scale; // 1/N for FP32
    float clip_c = p.clip_coef;
    float vf_c = p.vf_coef;
    float ent_c = p.ent_coef;
    float adv_mean = metrics->adv_mean;
    float adv_inv_std = metrics->adv_inv_std;

    uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < N; i += stride) {
        uint base = i * A;
        float ls[16];
        float max_l = -1e30f;
        for (uint a = 0u; a < A; ++a) {
            float v = logits[base + a];
            ls[a] = v;
            if (v > max_l) max_l = v;
        }
        float sum_e = 0.0f;
        for (uint a = 0u; a < A; ++a) sum_e += exp(ls[a] - max_l);
        float lse = max_l + log(sum_e);

        float probs[16];
        float logps[16];
        float ent = 0.0f;
        for (uint a = 0u; a < A; ++a) {
            float lp = ls[a] - lse;
            float pr = exp(lp);
            logps[a] = lp;
            probs[a] = pr;
            ent -= pr * lp;
        }

        uint act = (uint)actions[i];
        float new_lp = logps[act];
        float log_ratio = new_lp - old_logprobs[i];
        float ratio = exp(clamp(log_ratio, -20.0f, 20.0f));
        float approx_kl = (ratio - 1.0f) - log_ratio;
        float clipfrac = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;

        float adv = (advantages[i] - adv_mean) * adv_inv_std;
        float pg1 = -adv * ratio;
        bool pg_is_clipped = fabs(ratio - 1.0f) > clip_c;
        float ratio_clipped = clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
        float pg2 = -adv * ratio_clipped;
        float pg_loss = (pg_is_clipped && pg2 > pg1) ? pg2 : pg1;
        float g_logp  = (pg_is_clipped && pg2 > pg1) ? 0.0f : (-adv * ratio);

        for (uint a = 0u; a < A; ++a) {
            float ind = (a == act) ? 1.0f : 0.0f;
            float dl = g_logp * (ind - probs[a]) + ent_c * probs[a] * (logps[a] + ent);
            d_logits[base + a] = dl * gscale;
        }

        float val = values[i];
        float old_v = old_values[i];
        float ret = returns[i];
        float v_diff = val - ret;
        float v_loss_unclipped = v_diff * v_diff;
        bool v_is_clipped = fabs(val - old_v) > clip_c;
        float v_clipped = old_v + clamp(val - old_v, -clip_c, clip_c);
        float v_diff_clipped = v_clipped - ret;
        float v_loss_clipped = v_diff_clipped * v_diff_clipped;

        float vf_loss = 0.5f * ((v_is_clipped && v_loss_clipped > v_loss_unclipped) ? v_loss_clipped : v_loss_unclipped);
        float dv      = (v_is_clipped && v_loss_clipped > v_loss_unclipped) ? 0.0f : (vf_c * v_diff);
        d_values[i] = dv * gscale;

        acc_pg += pg_loss;
        acc_vf += vf_loss;
        acc_ent += ent;
        acc_kl += approx_kl;
        acc_cf += clipfrac;
    }

    s_pg[lid] = acc_pg; s_vf[lid] = acc_vf; s_ent[lid] = acc_ent; s_kl[lid] = acc_kl; s_cf[lid] = acc_cf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            s_pg[lid]  += s_pg[lid + s];
            s_vf[lid]  += s_vf[lid + s];
            s_ent[lid] += s_ent[lid + s];
            s_kl[lid]  += s_kl[lid + s];
            s_cf[lid]  += s_cf[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        partial_m[gid * 5u + 0u] = s_pg[0];
        partial_m[gid * 5u + 1u] = s_vf[0];
        partial_m[gid * 5u + 2u] = s_ent[0];
        partial_m[gid * 5u + 3u] = s_kl[0];
        partial_m[gid * 5u + 4u] = s_cf[0];
    }
}

// FP16 Mixed-Precision PPO Loss: computes everything in FP32, writes O(1)-scaled half gradients
// (d_logits_f16 padded to A_pad, d_values_f16 stride 2 halfs = 4B) — zero FP16 subnormal underflow!
kernel void ppo_loss_grad_p1_f16(
    device const float*         logits       [[buffer(0)]],
    device const float*         values       [[buffer(1)]],
    device const int32_t*       actions      [[buffer(2)]],
    device const float*         old_logprobs [[buffer(3)]],
    device const float*         old_values   [[buffer(4)]],
    device const float*         advantages   [[buffer(5)]],
    device const float*         returns      [[buffer(6)]],
    device const PpoMetricsBuf* metrics      [[buffer(7)]],
    device half*                d_logits_f16 [[buffer(8)]],  // [N, A_pad]
    device half*                d_values_f16 [[buffer(9)]],  // [N, 2] (rowBytes=4)
    device float*               partial_m    [[buffer(10)]],
    constant PpoLossParams&     p            [[buffer(11)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint num_groups [[threadgroups_per_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_pg[256];
    threadgroup float s_vf[256];
    threadgroup float s_ent[256];
    threadgroup float s_kl[256];
    threadgroup float s_cf[256];

    float acc_pg = 0.0f, acc_vf = 0.0f, acc_ent = 0.0f, acc_kl = 0.0f, acc_cf = 0.0f;

    uint N = p.N;
    uint A = p.A;
    uint A_pad = p.A_pad;
    float gscale = p.grad_scale; // 1.0f in O(1)-scaled FP16 mode!
    float clip_c = p.clip_coef;
    float vf_c = p.vf_coef;
    float ent_c = p.ent_coef;
    float adv_mean = metrics->adv_mean;
    float adv_inv_std = metrics->adv_inv_std;

    uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < N; i += stride) {
        uint base = i * A;
        float ls[16];
        float max_l = -1e30f;
        for (uint a = 0u; a < A; ++a) {
            float v = logits[base + a];
            ls[a] = v;
            if (v > max_l) max_l = v;
        }
        float sum_e = 0.0f;
        for (uint a = 0u; a < A; ++a) sum_e += exp(ls[a] - max_l);
        float lse = max_l + log(sum_e);

        float probs[16];
        float logps[16];
        float ent = 0.0f;
        for (uint a = 0u; a < A; ++a) {
            float lp = ls[a] - lse;
            float pr = exp(lp);
            logps[a] = lp;
            probs[a] = pr;
            ent -= pr * lp;
        }

        uint act = (uint)actions[i];
        float new_lp = logps[act];
        float log_ratio = new_lp - old_logprobs[i];
        float ratio = exp(clamp(log_ratio, -20.0f, 20.0f));
        float approx_kl = (ratio - 1.0f) - log_ratio;
        float clipfrac = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;

        float adv = (advantages[i] - adv_mean) * adv_inv_std;
        float pg1 = -adv * ratio;
        bool pg_is_clipped = fabs(ratio - 1.0f) > clip_c;
        float ratio_clipped = clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
        float pg2 = -adv * ratio_clipped;
        float pg_loss = (pg_is_clipped && pg2 > pg1) ? pg2 : pg1;
        float g_logp  = (pg_is_clipped && pg2 > pg1) ? 0.0f : (-adv * ratio);

        uint out_base = i * A_pad;
        for (uint a = 0u; a < A; ++a) {
            float ind = (a == act) ? 1.0f : 0.0f;
            float dl = g_logp * (ind - probs[a]) + ent_c * probs[a] * (logps[a] + ent);
            d_logits_f16[out_base + a] = half(dl * gscale);
        }
        for (uint a = A; a < A_pad; ++a) {
            d_logits_f16[out_base + a] = half(0.0h);
        }

        float val = values[i];
        float old_v = old_values[i];
        float ret = returns[i];
        float v_diff = val - ret;
        float v_loss_unclipped = v_diff * v_diff;
        bool v_is_clipped = fabs(val - old_v) > clip_c;
        float v_clipped = old_v + clamp(val - old_v, -clip_c, clip_c);
        float v_diff_clipped = v_clipped - ret;
        float v_loss_clipped = v_diff_clipped * v_diff_clipped;

        float vf_loss = 0.5f * ((v_is_clipped && v_loss_clipped > v_loss_unclipped) ? v_loss_clipped : v_loss_unclipped);
        float dv      = (v_is_clipped && v_loss_clipped > v_loss_unclipped) ? 0.0f : (vf_c * v_diff);
        d_values_f16[i * 2u]      = half(dv * gscale);
        d_values_f16[i * 2u + 1u] = half(0.0h);

        acc_pg += pg_loss;
        acc_vf += vf_loss;
        acc_ent += ent;
        acc_kl += approx_kl;
        acc_cf += clipfrac;
    }

    s_pg[lid] = acc_pg; s_vf[lid] = acc_vf; s_ent[lid] = acc_ent; s_kl[lid] = acc_kl; s_cf[lid] = acc_cf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            s_pg[lid]  += s_pg[lid + s];
            s_vf[lid]  += s_vf[lid + s];
            s_ent[lid] += s_ent[lid + s];
            s_kl[lid]  += s_kl[lid + s];
            s_cf[lid]  += s_cf[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        partial_m[gid * 5u + 0u] = s_pg[0];
        partial_m[gid * 5u + 1u] = s_vf[0];
        partial_m[gid * 5u + 2u] = s_ent[0];
        partial_m[gid * 5u + 3u] = s_kl[0];
        partial_m[gid * 5u + 4u] = s_cf[0];
    }
}

kernel void ppo_loss_metrics_finalize(
    device const float*     partial_m [[buffer(0)]],
    device PpoMetricsBuf*   metrics   [[buffer(1)]],
    constant PpoLossParams& p         [[buffer(2)]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float s_pg[128];
    threadgroup float s_vf[128];
    threadgroup float s_ent[128];
    threadgroup float s_kl[128];
    threadgroup float s_cf[128];

    s_pg[lid]  = partial_m[lid * 5u + 0u];
    s_vf[lid]  = partial_m[lid * 5u + 1u];
    s_ent[lid] = partial_m[lid * 5u + 2u];
    s_kl[lid]  = partial_m[lid * 5u + 3u];
    s_cf[lid]  = partial_m[lid * 5u + 4u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (lid < s) {
            s_pg[lid]  += s_pg[lid + s];
            s_vf[lid]  += s_vf[lid + s];
            s_ent[lid] += s_ent[lid + s];
            s_kl[lid]  += s_kl[lid + s];
            s_cf[lid]  += s_cf[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0u) {
        float inv_N = 1.0f / (float)p.N;
        metrics->pg_loss   = s_pg[0] * inv_N;
        metrics->vf_loss   = s_vf[0] * inv_N;
        metrics->ent_loss  = s_ent[0] * inv_N;
        metrics->approx_kl = s_kl[0] * inv_N;
        metrics->clipfrac  = s_cf[0] * inv_N;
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
    if (lid == 0u) {
        partial_norm[gid] = sdata[0];
    }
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
    float clip_scale = (grad_norm > p.max_grad_norm)
        ? (p.max_grad_norm / (grad_norm + 1e-6f))
        : 1.0f;

    if (gid == 0u && lid == 0u && metrics) {
        metrics->grad_norm = grad_norm;
    }

    uint idx = gid * tg_size + lid;
    if (idx >= p.total_params) return;

    float g = grads[idx] * clip_scale;
    float m = p.beta1 * opt_m[idx] + (1.0f - p.beta1) * g;
    float v = p.beta2 * opt_v[idx] + (1.0f - p.beta2) * g * g;
    opt_m[idx] = m;
    opt_v[idx] = v;

    float m_hat = m * p.bc1_inv;
    float v_hat = v * p.bc2_inv;
    float w = weights[idx];
    w = w * (1.0f - p.lr * p.weight_decay) - p.lr * m_hat / (sqrt(v_hat) + p.eps);
    weights[idx] = w;
    grads[idx] = 0.0f;
}

// Mixed-precision AdamW: updates FP32 master weights + writes FP16 shadow inline (zero extra kernel!)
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
    float clip_scale = (grad_norm > p.max_grad_norm)
        ? (p.max_grad_norm / (grad_norm + 1e-6f))
        : 1.0f;

    if (gid == 0u && lid == 0u && metrics) {
        metrics->grad_norm = grad_norm;
    }

    uint idx = gid * tg_size + lid;
    if (idx >= p.total_params) return;

    float g = grads[idx] * clip_scale;
    float m = p.beta1 * opt_m[idx] + (1.0f - p.beta1) * g;
    float v = p.beta2 * opt_v[idx] + (1.0f - p.beta2) * g * g;
    opt_m[idx] = m;
    opt_v[idx] = v;

    float m_hat = m * p.bc1_inv;
    float v_hat = v * p.bc2_inv;
    float w = weights[idx];
    w = w * (1.0f - p.lr * p.weight_decay) - p.lr * m_hat / (sqrt(v_hat) + p.eps);
    weights[idx] = w;
    weights_f16[idx] = half(w);
    grads[idx] = 0.0f;
}
