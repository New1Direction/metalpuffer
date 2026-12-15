#include "common.h"

static inline float mp_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// ============================================================================
// Fused Bias + SiLU Forward & Backward (2D Grid: gid.x = d, gid.y = n — zero mod/div)
// ============================================================================
kernel void bias_silu_fwd(
    device const float*      pre  [[buffer(0)]],
    device const float*      bias [[buffer(1)]],
    device float*            out  [[buffer(2)]],
    constant BiasActParams&  p    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D || gid.y >= p.N) return;
    uint idx = gid.y * p.D + gid.x;
    float u = pre[idx] + bias[gid.x];
    float s = mp_sigmoid(u);
    out[idx] = u * s;
}

kernel void bias_silu_bwd(
    device const float*     dy    [[buffer(0)]],
    device const float*     pre   [[buffer(1)]],
    device const float*     bias  [[buffer(2)]],
    device float*           du    [[buffer(3)]],
    constant BiasActParams& p     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D || gid.y >= p.N) return;
    uint idx = gid.y * p.D + gid.x;
    float u = pre[idx] + bias[gid.x];
    float s = mp_sigmoid(u);
    du[idx] = dy[idx] * s * (1.0f + u * (1.0f - s));
}

// ============================================================================
// Bias Add & Coalesced 2-Stage Bias Gradient Reduction
// ============================================================================
kernel void bias_add_inplace(
    device float*           x    [[buffer(0)]],
    device const float*     bias [[buffer(1)]],
    constant BiasActParams& p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D || gid.y >= p.N) return;
    x[gid.y * p.D + gid.x] += bias[gid.x];
}

kernel void add_scalar_bias_out(
    device const float* raw_in [[buffer(0)]],
    device const float* bias   [[buffer(1)]],
    device float*       out    [[buffer(2)]],
    constant uint32_t&  N      [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= N) return;
    out[tid] = raw_in[tid] + bias[0];
}

// Stage 1: 100% coalesced row-major partial column sum across 32 row splits
// Grid: (ceil(D/32), 32) threadgroups of (32, 8) threads
kernel void reduce_bias_p1(
    device const float*     dy       [[buffer(0)]],
    device float*           partials [[buffer(1)]], // [32 * D]
    constant BiasActParams& p        [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]],
    uint2 ntg  [[threadgroups_per_grid]]
) {
    threadgroup float sdata[8][32];
    uint d = tgid.x * 32u + lid.x;
    float sum = 0.0f;
    if (d < p.D) {
        uint split = tgid.y;
        uint num_splits = ntg.y;
        uint stride = num_splits * 8u;
        uint n_start = split * 8u + lid.y;
        uint D = p.D;
        uint N = p.N;
        for (uint n = n_start; n < N; n += stride) {
            sum += dy[n * D + d];
        }
    }
    sdata[lid.y][lid.x] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y < 4u) sdata[lid.y][lid.x] += sdata[lid.y + 4u][lid.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y < 2u) sdata[lid.y][lid.x] += sdata[lid.y + 2u][lid.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y == 0u && d < p.D) {
        partials[tgid.y * p.D + d] = sdata[0][lid.x] + sdata[1][lid.x];
    }
}

// Stage 2: Finalize 32 partials -> db[d]
kernel void reduce_bias_p2(
    device const float*     partials [[buffer(0)]], // [32 * D]
    device float*           db       [[buffer(1)]], // [D]
    constant BiasActParams& p        [[buffer(2)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.D) return;
    float sum = 0.0f;
    uint D = p.D;
    for (uint s = 0u; s < 32u; ++s) {
        sum += partials[s * D + d];
    }
    db[d] = sum;
}

// ============================================================================
// Fused MinGRU + Highway Step Kernel (Rollout T = 1)
// blk_proj layout: [B, 3*H] = [z_logit (0..H-1), h_raw (H..2H-1), g_pre (2H..3H-1)]
// ============================================================================
kernel void mingru_highway_step_fwd(
    device const float*    blk_proj [[buffer(0)]], // [B, 3*H]
    device const float*    b_blk    [[buffer(1)]], // [3*H]
    device const float*    x_in     [[buffer(2)]], // [B, H]
    device const float*    h_prev   [[buffer(3)]], // [B, H]
    device const float*    done     [[buffer(4)]], // [B]
    device float*          h_new    [[buffer(5)]], // [B, H] (may alias h_prev)
    device float*          x_out    [[buffer(6)]], // [B, H]
    constant MinGRUParams& p        [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint b = gid.y;
    if (h >= p.H || b >= p.B) return;
    uint H = p.H;
    uint idx = b * H + h;
    uint p_base = b * (3u * H);

    float z = mp_sigmoid(blk_proj[p_base + h] + b_blk[h]);
    float h_tilde = tanh(blk_proj[p_base + H + h] + b_blk[H + h]);
    float h_in = (done[b] != 0.0f) ? 0.0f : h_prev[idx];
    float h_val = (1.0f - z) * h_in + z * h_tilde;
    h_new[idx] = h_val;

    float g = mp_sigmoid(blk_proj[p_base + 2u * H + h] + b_blk[2u * H + h]);
    x_out[idx] = g * h_val + (1.0f - g) * x_in[idx];
}

// ============================================================================
// Fused MinGRU + Highway Sequence Forward Scan (Training T = bptt)
// 2D grid: gid.x = h in [0, H-1], gid.y = b in [0, MB-1]
// ============================================================================
kernel void mingru_highway_scan_fwd(
    device const float*    blk_proj [[buffer(0)]], // [T, B, 3*H]
    device const float*    b_blk    [[buffer(1)]], // [3*H]
    device const float*    x_in     [[buffer(2)]], // [T, B, H]
    device const float*    h0       [[buffer(3)]], // [B, H]
    device const float*    dones    [[buffer(4)]], // [T, B]
    device float*          mg_out   [[buffer(5)]], // [T, B, H]
    device float*          x_out    [[buffer(6)]], // [T, B, H]
    constant MinGRUParams& p        [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint b = gid.y;
    if (h >= p.H || b >= p.B) return;
    uint T = p.T;
    uint B = p.B;
    uint H = p.H;

    float h_state = h0[b * H + h];
    float bz = b_blk[h];
    float bh = b_blk[H + h];
    float bg = b_blk[2u * H + h];
    uint stride_proj = 3u * H;

    for (uint t = 0u; t < T; ++t) {
        uint tb = t * B + b;
        uint idx = tb * H + h;
        uint p_idx = tb * stride_proj;

        float h_in = (dones[tb] != 0.0f) ? 0.0f : h_state;
        float z = mp_sigmoid(blk_proj[p_idx + h] + bz);
        float h_tilde = tanh(blk_proj[p_idx + H + h] + bh);
        h_state = (1.0f - z) * h_in + z * h_tilde;
        mg_out[idx] = h_state;

        float g = mp_sigmoid(blk_proj[p_idx + 2u * H + h] + bg);
        x_out[idx] = g * h_state + (1.0f - g) * x_in[idx];
    }
}

// ============================================================================
// Fused Highway + MinGRU Sequence Backward Scan with Register-Fused Temporal db
// Eliminates t_d_mg_out DRAM round-trip and reduces db reduction size by T (32x)
// ============================================================================
kernel void mingru_highway_scan_bwd(
    device const float*    dy         [[buffer(0)]],  // [T, B, H]
    device const float*    x_in       [[buffer(1)]],  // [T, B, H]
    device const float*    mg_out     [[buffer(2)]],  // [T, B, H]
    device const float*    h0         [[buffer(3)]],  // [B, H]
    device const float*    blk_proj   [[buffer(4)]],  // [T, B, 3*H]
    device const float*    b_blk      [[buffer(5)]],  // [3*H]
    device const float*    dones      [[buffer(6)]],  // [T, B]
    device float*          d_blk_proj [[buffer(7)]],  // [T, B, 3*H]
    device float*          dx_skip    [[buffer(8)]],  // [T, B, H]
    device float*          d_h0       [[buffer(9)]],  // [B, H]
    device float*          db_seq     [[buffer(10)]], // [B, 3*H] temporal-reduced bias grads
    constant MinGRUParams& p          [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint b = gid.y;
    if (h >= p.H || b >= p.B) return;
    uint T = p.T;
    uint B = p.B;
    uint H = p.H;

    float dh_next = 0.0f;
    float acc_db_z = 0.0f;
    float acc_db_h = 0.0f;
    float acc_db_g = 0.0f;

    float bz = b_blk[h];
    float bh = b_blk[H + h];
    float bg = b_blk[2u * H + h];
    uint stride_proj = 3u * H;

    for (int t = (int)T - 1; t >= 0; --t) {
        uint tb = (uint)t * B + b;
        uint idx = tb * H + h;
        uint p_idx = tb * stride_proj;

        // 1. Highway backward in registers
        float dy_t = dy[idx];
        float x_t  = x_in[idx];
        float fx_t = mg_out[idx];
        float g    = mp_sigmoid(blk_proj[p_idx + 2u * H + h] + bg);

        float dfx = dy_t * g;
        dx_skip[idx] = dy_t * (1.0f - g);
        float dg_logit = dy_t * (fx_t - x_t) * g * (1.0f - g);
        d_blk_proj[p_idx + 2u * H + h] = dg_logit;
        acc_db_g += dg_logit;

        // 2. MinGRU backward in registers
        float d_mask = (dones[tb] != 0.0f) ? 0.0f : 1.0f;
        float h_prev_t = (t == 0) ? h0[b * H + h] : mg_out[((uint)(t - 1) * B + b) * H + h];
        float h_in = h_prev_t * d_mask;

        float z = mp_sigmoid(blk_proj[p_idx + h] + bz);
        float h_tilde = tanh(blk_proj[p_idx + H + h] + bh);

        float dh = dfx + dh_next;
        float dz_logit = dh * (h_tilde - h_in) * z * (1.0f - z);
        float dh_raw   = (dh * z) * (1.0f - h_tilde * h_tilde);
        d_blk_proj[p_idx + h]     = dz_logit;
        d_blk_proj[p_idx + H + h] = dh_raw;
        acc_db_z += dz_logit;
        acc_db_h += dh_raw;

        dh_next = dh * (1.0f - z) * d_mask;
    }

    d_h0[b * H + h] = dh_next;
    uint db_base = b * stride_proj;
    db_seq[db_base + h]          = acc_db_z;
    db_seq[db_base + H + h]      = acc_db_h;
    db_seq[db_base + 2u * H + h] = acc_db_g;
}

// ============================================================================
// Fused Policy Head Bias + Softmax + Categorical Sample (PCG32) + Critic Bias
// ============================================================================
kernel void policy_rng_init(
    device Pcg32*           rngs [[buffer(0)]],
    constant SampleParams&  p    [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.B) return;
    uint64_t seed = ((uint64_t)p.step_seed_hi << 32) | (uint64_t)p.step_seed_lo;
    Pcg32 r;
    pcg32_seed(&r, seed + (uint64_t)tid * 1442695040888963407ULL + 6364136223846793005ULL, (uint64_t)tid + 99991ULL);
    rngs[tid] = r;
}

kernel void sample_categorical_rollout(
    device const float*     raw_logits [[buffer(0)]], // [B, A]
    device const float*     b_actor    [[buffer(1)]], // [A]
    device const float*     raw_values [[buffer(2)]], // [B]
    device const float*     b_critic   [[buffer(3)]], // [1]
    device Pcg32*           rngs       [[buffer(4)]], // [B]
    device int32_t*         actions    [[buffer(5)]], // [B]
    device float*           logprobs   [[buffer(6)]], // [B]
    device float*           values     [[buffer(7)]], // [B]
    constant SampleParams&  p          [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.B) return;
    uint A = p.A;
    float logits[16];
    uint base = tid * A;

    float max_l = -1e30f;
    for (uint a = 0u; a < A; ++a) {
        float v = raw_logits[base + a] + b_actor[a];
        logits[a] = v;
        if (v > max_l) max_l = v;
    }

    float probs[16];
    float sum_exp = 0.0f;
    for (uint a = 0u; a < A; ++a) {
        float e = exp(logits[a] - max_l);
        probs[a] = e;
        sum_exp += e;
    }
    float inv_sum = 1.0f / sum_exp;
    float lse = max_l + log(sum_exp);

    Pcg32 rng = rngs[tid];
    float u = pcg32_uniform(&rng);
    rngs[tid] = rng;

    float cdf = 0.0f;
    uint chosen = A - 1u;
    for (uint a = 0u; a < A; ++a) {
        cdf += probs[a] * inv_sum;
        if (u < cdf) {
            chosen = a;
            break;
        }
    }

    actions[tid] = (int32_t)chosen;
    logprobs[tid] = logits[chosen] - lse;
    values[tid] = raw_values[tid] + b_critic[0];
}
