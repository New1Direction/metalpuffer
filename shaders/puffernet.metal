#include "common.h"

static inline float mp_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float4 mp_sigmoid4(float4 x) {
    return 1.0f / (1.0f + exp(-x));
}

// ============================================================================
// Type Casting Helpers (FP32 <-> FP16)
// ============================================================================
kernel void cast_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half*        dst [[buffer(1)]],
    constant uint32_t&  count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < count) {
        dst[tid] = half(src[tid]);
    }
}

kernel void cast_obs_f32_to_f16_pad(
    device const float*     src [[buffer(0)]], // [N, obs_dim]
    device half*            dst [[buffer(1)]], // [N, obs_dim_pad]
    constant BiasActParams& p   [[buffer(2)]], // N=rows, D=obs_dim, D_stride=obs_dim_pad
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D_stride || gid.y >= p.N) return;
    half val = (gid.x < p.D) ? half(src[gid.y * p.D + gid.x]) : half(0.0h);
    dst[gid.y * p.D_stride + gid.x] = val;
}

// ============================================================================
// Fused Bias + SiLU Forward & Backward (FP32 + Vectorized half4 FP16)
// ============================================================================
kernel void bias_silu_fwd(
    device const float*     pre  [[buffer(0)]],
    device const float*     bias [[buffer(1)]],
    device float*           out  [[buffer(2)]],
    constant BiasActParams& p    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D || gid.y >= p.N) return;
    uint idx = gid.y * p.D + gid.x;
    float u = pre[idx] + bias[gid.x];
    float s = mp_sigmoid(u);
    out[idx] = u * s;
}

kernel void bias_silu_bwd(
    device const float*     dy   [[buffer(0)]],
    device const float*     pre  [[buffer(1)]],
    device const float*     bias [[buffer(2)]],
    device float*           du   [[buffer(3)]],
    constant BiasActParams& p    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D || gid.y >= p.N) return;
    uint idx = gid.y * p.D + gid.x;
    float u = pre[idx] + bias[gid.x];
    float s = mp_sigmoid(u);
    du[idx] = dy[idx] * s * (1.0f + u * (1.0f - s));
}

// Vectorized half4 Bias + SiLU (D must be multiple of 4; grid.x = D/4, grid.y = N)
kernel void bias_silu_fwd_f16(
    device const half4*     pre  [[buffer(0)]],
    device const float4*    bias [[buffer(1)]],
    device half4*           out  [[buffer(2)]],
    constant BiasActParams& p    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint D4 = p.D >> 2u;
    if (gid.x >= D4 || gid.y >= p.N) return;
    uint idx = gid.y * D4 + gid.x;
    float4 u = float4(pre[idx]) + bias[gid.x];
    float4 s = mp_sigmoid4(u);
    out[idx] = half4(u * s);
}

kernel void bias_silu_bwd_f16(
    device const half4*     dy   [[buffer(0)]],
    device const half4*     pre  [[buffer(1)]],
    device const float4*    bias [[buffer(2)]],
    device half4*           du   [[buffer(3)]],
    constant BiasActParams& p    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint D4 = p.D >> 2u;
    if (gid.x >= D4 || gid.y >= p.N) return;
    uint idx = gid.y * D4 + gid.x;
    float4 u = float4(pre[idx]) + bias[gid.x];
    float4 s = mp_sigmoid4(u);
    du[idx] = half4(float4(dy[idx]) * s * (1.0f + u * (1.0f - s)));
}

// ============================================================================
// Bias Add & Coalesced 2-Stage Bias Gradient Reduction (FP32 & FP16 input)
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

// Stage 1 (FP32 input): 100% coalesced row-major partial column sum across 32 row splits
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
        uint stride = ntg.y * 8u;
        uint n_start = tgid.y * 8u + lid.y;
        uint S = p.D_stride;
        uint N = p.N;
        for (uint n = n_start; n < N; n += stride) {
            sum += dy[n * S + d];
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

// Stage 1 (FP16 input): accumulates in FP32 registers for zero precision loss
kernel void reduce_bias_p1_f16(
    device const half*      dy       [[buffer(0)]],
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
        uint stride = ntg.y * 8u;
        uint n_start = tgid.y * 8u + lid.y;
        uint S = p.D_stride;
        uint N = p.N;
        for (uint n = n_start; n < N; n += stride) {
            sum += float(dy[n * S + d]);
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

// Stage 2: Finalize 32 FP32 partials with optional scale (1.0 in FP32, 1/N in FP16 O(1) mode)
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
    db[d] = sum * p.scale;
}

// ============================================================================
// Fused MinGRU + Highway Step Kernel (Rollout T = 1) — FP32 & half4 FP16
// ============================================================================
kernel void mingru_highway_step_fwd(
    device const float*    blk_proj [[buffer(0)]],
    device const float*    b_blk    [[buffer(1)]],
    device const float*    x_in     [[buffer(2)]],
    device const float*    h_prev   [[buffer(3)]],
    device const float*    done     [[buffer(4)]],
    device float*          h_new    [[buffer(5)]],
    device float*          x_out    [[buffer(6)]],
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

// half4 vectorized rollout step: grid.x = H/4, grid.y = B
kernel void mingru_highway_step_fwd_f16(
    device const half4*    blk_proj [[buffer(0)]], // [B, 3*H/4]
    device const float4*   b_blk    [[buffer(1)]], // [3*H/4]
    device const half4*    x_in     [[buffer(2)]], // [B, H/4]
    device const half4*    h_prev   [[buffer(3)]], // [B, H/4]
    device const float*    done     [[buffer(4)]], // [B]
    device half4*          h_new    [[buffer(5)]], // [B, H/4]
    device half4*          x_out    [[buffer(6)]], // [B, H/4]
    constant MinGRUParams& p        [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint H4 = p.H >> 2u;
    uint h4 = gid.x;
    uint b  = gid.y;
    if (h4 >= H4 || b >= p.B) return;
    uint idx4 = b * H4 + h4;
    uint p_base4 = b * (3u * H4);

    float4 z = mp_sigmoid4(float4(blk_proj[p_base4 + h4]) + b_blk[h4]);
    float4 h_tilde = tanh(float4(blk_proj[p_base4 + H4 + h4]) + b_blk[H4 + h4]);
    float4 h_in = (done[b] != 0.0f) ? float4(0.0f) : float4(h_prev[idx4]);
    float4 h_val = (1.0f - z) * h_in + z * h_tilde;
    h_new[idx4] = half4(h_val);

    float4 g = mp_sigmoid4(float4(blk_proj[p_base4 + 2u * H4 + h4]) + b_blk[2u * H4 + h4]);
    x_out[idx4] = half4(g * h_val + (1.0f - g) * float4(x_in[idx4]));
}

// ============================================================================
// Fused MinGRU + Highway Sequence Forward & Backward Scan — FP32
// ============================================================================
kernel void mingru_highway_scan_fwd(
    device const float*    blk_proj [[buffer(0)]],
    device const float*    b_blk    [[buffer(1)]],
    device const float*    x_in     [[buffer(2)]],
    device const float*    h0       [[buffer(3)]],
    device const float*    dones    [[buffer(4)]],
    device float*          mg_out   [[buffer(5)]],
    device float*          x_out    [[buffer(6)]],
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

kernel void mingru_highway_scan_bwd(
    device const float*    dy         [[buffer(0)]],
    device const float*    x_in       [[buffer(1)]],
    device const float*    mg_out     [[buffer(2)]],
    device const float*    h0         [[buffer(3)]],
    device const float*    blk_proj   [[buffer(4)]],
    device const float*    b_blk      [[buffer(5)]],
    device const float*    dones      [[buffer(6)]],
    device float*          d_blk_proj [[buffer(7)]],
    device float*          dx_skip    [[buffer(8)]],
    device float*          d_h0       [[buffer(9)]],
    device float*          db_seq     [[buffer(10)]],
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

        float dy_t = dy[idx];
        float x_t  = x_in[idx];
        float fx_t = mg_out[idx];
        float g    = mp_sigmoid(blk_proj[p_idx + 2u * H + h] + bg);

        float dfx = dy_t * g;
        dx_skip[idx] = dy_t * (1.0f - g);
        float dg_logit = dy_t * (fx_t - x_t) * g * (1.0f - g);
        d_blk_proj[p_idx + 2u * H + h] = dg_logit;
        acc_db_g += dg_logit;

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
// Fused MinGRU + Highway Sequence Scan — half2 Vectorized DRAM, Low-Register FP32 Math
// grid.x = H/2, grid.y = MB (doubles occupancy vs half4 on Apple M4!)
// ============================================================================
static inline float2 mp_sigmoid2(float2 x) {
    return 1.0f / (1.0f + exp(-x));
}

kernel void mingru_highway_scan_fwd_f16(
    device const half2*    blk_proj [[buffer(0)]],
    device const float2*   b_blk    [[buffer(1)]],
    device const half2*    x_in     [[buffer(2)]],
    device const half2*    h0       [[buffer(3)]],
    device const float*    dones    [[buffer(4)]],
    device half2*          mg_out   [[buffer(5)]],
    device half2*          x_out    [[buffer(6)]],
    constant MinGRUParams& p        [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint H2 = p.H >> 1u;
    uint h2 = gid.x;
    uint b  = gid.y;
    if (h2 >= H2 || b >= p.B) return;
    uint T = p.T;
    uint B = p.B;

    float2 h_state = float2(h0[b * H2 + h2]);
    float2 bz = b_blk[h2];
    float2 bh = b_blk[H2 + h2];
    float2 bg = b_blk[2u * H2 + h2];
    uint stride_proj2 = 3u * H2;

    for (uint t = 0u; t < T; ++t) {
        uint tb = t * B + b;
        uint idx2 = tb * H2 + h2;
        uint p_idx2 = tb * stride_proj2;

        float2 h_in = (dones[tb] != 0.0f) ? float2(0.0f) : h_state;
        float2 z = mp_sigmoid2(float2(blk_proj[p_idx2 + h2]) + bz);
        float2 h_tilde = tanh(float2(blk_proj[p_idx2 + H2 + h2]) + bh);
        h_state = (1.0f - z) * h_in + z * h_tilde;
        mg_out[idx2] = half2(h_state);

        float2 g = mp_sigmoid2(float2(blk_proj[p_idx2 + 2u * H2 + h2]) + bg);
        x_out[idx2] = half2(g * h_state + (1.0f - g) * float2(x_in[idx2]));
    }
}

kernel void mingru_highway_scan_bwd_f16(
    device const half2*    dy         [[buffer(0)]],
    device const half2*    x_in       [[buffer(1)]],
    device const half2*    mg_out     [[buffer(2)]],
    device const half2*    h0         [[buffer(3)]],
    device const half2*    blk_proj   [[buffer(4)]],
    device const float2*   b_blk      [[buffer(5)]],
    device const float*    dones      [[buffer(6)]],
    device half2*          d_blk_proj [[buffer(7)]],
    device half2*          dx_skip    [[buffer(8)]],
    device float2*         d_h0       [[buffer(9)]],
    device float2*         db_seq     [[buffer(10)]],
    constant MinGRUParams& p          [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint H2 = p.H >> 1u;
    uint h2 = gid.x;
    uint b  = gid.y;
    if (h2 >= H2 || b >= p.B) return;
    uint T = p.T;
    uint B = p.B;

    float2 dh_next  = float2(0.0f);
    float2 acc_db_z = float2(0.0f);
    float2 acc_db_h = float2(0.0f);
    float2 acc_db_g = float2(0.0f);

    float2 bz = b_blk[h2];
    float2 bh = b_blk[H2 + h2];
    float2 bg = b_blk[2u * H2 + h2];
    uint stride_proj2 = 3u * H2;

    for (int t = (int)T - 1; t >= 0; --t) {
        uint tb = (uint)t * B + b;
        uint idx2 = tb * H2 + h2;
        uint p_idx2 = tb * stride_proj2;

        float2 dy_t = float2(dy[idx2]);
        float2 x_t  = float2(x_in[idx2]);
        float2 fx_t = float2(mg_out[idx2]);
        float2 g    = mp_sigmoid2(float2(blk_proj[p_idx2 + 2u * H2 + h2]) + bg);

        float2 dfx = dy_t * g;
        dx_skip[idx2] = half2(dy_t * (1.0f - g));
        float2 dg_logit = dy_t * (fx_t - x_t) * g * (1.0f - g);
        d_blk_proj[p_idx2 + 2u * H2 + h2] = half2(dg_logit);
        acc_db_g += dg_logit;

        float d_mask = (dones[tb] != 0.0f) ? 0.0f : 1.0f;
        float2 h_prev_t = (t == 0) ? float2(h0[b * H2 + h2]) : float2(mg_out[((uint)(t - 1) * B + b) * H2 + h2]);
        float2 h_in = h_prev_t * d_mask;

        float2 z = mp_sigmoid2(float2(blk_proj[p_idx2 + h2]) + bz);
        float2 h_tilde = tanh(float2(blk_proj[p_idx2 + H2 + h2]) + bh);

        float2 dh = dfx + dh_next;
        float2 dz_logit = dh * (h_tilde - h_in) * z * (1.0f - z);
        float2 dh_raw   = (dh * z) * (1.0f - h_tilde * h_tilde);
        d_blk_proj[p_idx2 + h2]      = half2(dz_logit);
        d_blk_proj[p_idx2 + H2 + h2] = half2(dh_raw);
        acc_db_z += dz_logit;
        acc_db_h += dh_raw;

        dh_next = dh * (1.0f - z) * d_mask;
    }

    d_h0[b * H2 + h2] = dh_next;
    uint db_base2 = b * stride_proj2;
    db_seq[db_base2 + h2]           = acc_db_z;
    db_seq[db_base2 + H2 + h2]      = acc_db_h;
    db_seq[db_base2 + 2u * H2 + h2] = acc_db_g;
}

// ============================================================================
// Policy RNG Init + Fused Simdgroup Actor/Critic Heads + Categorical Sample
// Eliminates BOTH Actor & Critic MPS GEMM dispatches on every rollout step!
// 1 simdgroup (32 threads) per env b; 8 simdgroups (256 threads) per threadgroup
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

kernel void heads_sample_rollout_f16(
    device const half*      x        [[buffer(0)]], // [B, H]
    device const half*      W_actor  [[buffer(1)]], // [A, H]
    device const float*     b_actor  [[buffer(2)]], // [A]
    device const half*      W_critic [[buffer(3)]], // [1, H]
    device const float*     b_critic [[buffer(4)]], // [1]
    device Pcg32*           rngs     [[buffer(5)]], // [B]
    device int32_t*         actions  [[buffer(6)]], // [B]
    device float*           logprobs [[buffer(7)]], // [B]
    device float*           values   [[buffer(8)]], // [B]
    constant SampleParams&  p        [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid * 8u + sgid;
    if (b >= p.B) return;
    uint H = p.H;
    uint A = p.A;
    device const half* xb = x + b * H;

    float acc_v = 0.0f;
    float acc_a[8];
    for (uint a = 0u; a < A; ++a) acc_a[a] = 0.0f;

    for (uint k = lane; k < H; k += 32u) {
        float xv = float(xb[k]);
        acc_v += xv * float(W_critic[k]);
        for (uint a = 0u; a < A; ++a) {
            acc_a[a] += xv * float(W_actor[a * H + k]);
        }
    }

    float val = simd_sum(acc_v) + b_critic[0];
    float logits[8];
    for (uint a = 0u; a < A; ++a) {
        logits[a] = simd_sum(acc_a[a]) + b_actor[a];
    }

    if (lane == 0u) {
        float max_l = logits[0];
        for (uint a = 1u; a < A; ++a) if (logits[a] > max_l) max_l = logits[a];
        float probs[8];
        float sum_e = 0.0f;
        for (uint a = 0u; a < A; ++a) {
            float e = exp(logits[a] - max_l);
            probs[a] = e;
            sum_e += e;
        }
        float inv_s = 1.0f / sum_e;
        float lse = max_l + log(sum_e);

        Pcg32 rng = rngs[b];
        float u = pcg32_uniform(&rng);
        rngs[b] = rng;

        float cdf = 0.0f;
        uint chosen = A - 1u;
        for (uint a = 0u; a < A; ++a) {
            cdf += probs[a] * inv_s;
            if (u < cdf) { chosen = a; break; }
        }
        actions[b]  = (int32_t)chosen;
        logprobs[b] = logits[chosen] - lse;
        values[b]   = val;
    }
}

kernel void critic_boot_rollout_f16(
    device const half*      x        [[buffer(0)]], // [B, H]
    device const half*      W_critic [[buffer(1)]], // [1, H]
    device const float*     b_critic [[buffer(2)]], // [1]
    device float*           out_val  [[buffer(3)]], // [B]
    constant SampleParams&  p        [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid * 8u + sgid;
    if (b >= p.B) return;
    uint H = p.H;
    device const half* xb = x + b * H;
    float acc = 0.0f;
    for (uint k = lane; k < H; k += 32u) {
        acc += float(xb[k]) * float(W_critic[k]);
    }
    float val = simd_sum(acc) + b_critic[0];
    if (lane == 0u) out_val[b] = val;
}

kernel void heads_sample_rollout_f32(
    device const float*     x        [[buffer(0)]],
    device const float*     W_actor  [[buffer(1)]],
    device const float*     b_actor  [[buffer(2)]],
    device const float*     W_critic [[buffer(3)]],
    device const float*     b_critic [[buffer(4)]],
    device Pcg32*           rngs     [[buffer(5)]],
    device int32_t*         actions  [[buffer(6)]],
    device float*           logprobs [[buffer(7)]],
    device float*           values   [[buffer(8)]],
    constant SampleParams&  p        [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid * 8u + sgid;
    if (b >= p.B) return;
    uint H = p.H;
    uint A = p.A;
    device const float* xb = x + b * H;

    float acc_v = 0.0f;
    float acc_a[8];
    for (uint a = 0u; a < A; ++a) acc_a[a] = 0.0f;

    for (uint k = lane; k < H; k += 32u) {
        float xv = xb[k];
        acc_v += xv * W_critic[k];
        for (uint a = 0u; a < A; ++a) {
            acc_a[a] += xv * W_actor[a * H + k];
        }
    }

    float val = simd_sum(acc_v) + b_critic[0];
    float logits[8];
    for (uint a = 0u; a < A; ++a) {
        logits[a] = simd_sum(acc_a[a]) + b_actor[a];
    }

    if (lane == 0u) {
        float max_l = logits[0];
        for (uint a = 1u; a < A; ++a) if (logits[a] > max_l) max_l = logits[a];
        float probs[8];
        float sum_e = 0.0f;
        for (uint a = 0u; a < A; ++a) {
            float e = exp(logits[a] - max_l);
            probs[a] = e;
            sum_e += e;
        }
        float inv_s = 1.0f / sum_e;
        float lse = max_l + log(sum_e);

        Pcg32 rng = rngs[b];
        float u = pcg32_uniform(&rng);
        rngs[b] = rng;

        float cdf = 0.0f;
        uint chosen = A - 1u;
        for (uint a = 0u; a < A; ++a) {
            cdf += probs[a] * inv_s;
            if (u < cdf) { chosen = a; break; }
        }
        actions[b]  = (int32_t)chosen;
        logprobs[b] = logits[chosen] - lse;
        values[b]   = val;
    }
}

kernel void critic_boot_rollout_f32(
    device const float*     x        [[buffer(0)]],
    device const float*     W_critic [[buffer(1)]],
    device const float*     b_critic [[buffer(2)]],
    device float*           out_val  [[buffer(3)]],
    constant SampleParams&  p        [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid * 8u + sgid;
    if (b >= p.B) return;
    uint H = p.H;
    device const float* xb = x + b * H;
    float acc = 0.0f;
    for (uint k = lane; k < H; k += 32u) {
        acc += xb[k] * W_critic[k];
    }
    float val = simd_sum(acc) + b_critic[0];
    if (lane == 0u) out_val[b] = val;
}
