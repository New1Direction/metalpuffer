// Fused kernels of the v2 speed work (bench/v2/PLAN.md, Phase 2). They live in their own library so that adding
// one cannot change how the compiler builds an existing kernel of puffernet.metal or ppo.metal.
#include "common.h"

using namespace metal;

static inline float2 fz_sigmoid2(float2 x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float fz_symexp(float x) {
    return copysign(exp(min(fabs(x), 20.0f)) - 1.0f, x);
}

static inline float fz_symlog(float x) {
    return copysign(log(1.0f + fabs(x)), x);
}

// The lane of a simdgroup that holds row r (0..7) and column pair p (0..3) of an 8x8 accumulator.
static inline ushort fz_lane_of(uint r, uint p) {
    return (ushort)(((r & 4u) << 2) | ((p & 2u) << 2) | ((r & 3u) << 1) | (p & 1u));
}

// Zero-DRAM register RMSNorm across the 4 lanes (xor 1, xor 8) holding the 32 channels of an H=32 row.
static inline float fz_rmsnorm_inv_rms(thread const float2 (&u)[4]) {
    float ss = dot(u[0], u[0]) + dot(u[1], u[1]) + dot(u[2], u[2]) + dot(u[3], u[3]);
    ss += simd_shuffle_xor(ss, 1u);
    ss += simd_shuffle_xor(ss, 8u);
    return rsqrt(ss * (1.0f / 32.0f) + 1e-5f);
}

static inline void fz_rmsnorm_bwd_inplace(thread float2 (&dy)[4], thread const float2 (&u)[4]) {
    const float r = fz_rmsnorm_inv_rms(u);
    float2 u_hat[4];
    float ds = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        u_hat[j] = u[j] * r;
        ds += dot(dy[j], u_hat[j]);
    }
    ds += simd_shuffle_xor(ds, 1u);
    ds += simd_shuffle_xor(ds, 8u);
    const float coeff = ds * (1.0f / 32.0f);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        dy[j] = r * (dy[j] - u_hat[j] * coeff);
    }
}

// Tensor-core 32-bin HL-Gauss distributional critic evaluation on sX[64][36] (H=32 -> 4 simdgroup_half8x8 tiles).
// Returns sum_k softmax(z)_k * center_k for this thread's accumulator row (sgid * 8 + fr_r) across all 4 fr_c lanes.
static inline float fz_hl_gauss_eval_sX(
    threadgroup const half* sX,
    device const half*      W_crt,
    device const float*     b_crt,
    uint                    sgid,
    uint                    fr_c
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc_c[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) acc_c[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_half8x8 af;
        simdgroup_load(af, sX + (sgid * 8u) * 36u + kk, 36u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_half8x8 bf;
            simdgroup_load(bf, W_crt + (size_t)(j * 8u) * 32u + kk, 32u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_c[j], af, bf, acc_c[j]);
        }
    }
    float2 z_p[4];
    float max_z = -1e30f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = j * 8u + fr_c;
        z_p[j] = reinterpret_cast<thread float2&>(acc_c[j].thread_elements()) + float2(b_crt[c], b_crt[c + 1u]);
        max_z  = max(max_z, max(z_p[j].x, z_p[j].y));
    }
    max_z = max(max_z, simd_shuffle_xor(max_z, 1u));
    max_z = max(max_z, simd_shuffle_xor(max_z, 8u));

    float sum_e  = 0.0f;
    float sum_ec = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint   c   = j * 8u + fr_c;
        const float2 ctr = float2(HL_V_MIN + (float(c) + 0.5f) * HL_DELTA,
                                  HL_V_MIN + (float(c) + 1.5f) * HL_DELTA);
        const float2 ev  = exp(z_p[j] - max_z);
        sum_e  += ev.x + ev.y;
        sum_ec += dot(ev, ctr);
    }
    sum_e  += simd_shuffle_xor(sum_e, 1u);
    sum_e  += simd_shuffle_xor(sum_e, 8u);
    sum_ec += simd_shuffle_xor(sum_ec, 1u);
    sum_ec += simd_shuffle_xor(sum_ec, 8u);
    return sum_ec / max(sum_e, 1e-20f);
}

static inline half4 fz_load_obs4(
    device const half*  obs,
    device const float* rms_mean,
    device const float* rms_inv_std,
    uint gr, uint gc, uint B, uint obs_dim, uint K, uint use_obs_rms
) {
    if (gr >= B || gc >= K) return half4(0.0h);
    half4 raw = *(device const half4*)(obs + (size_t)gr * K + gc);
    if (use_obs_rms == 0u) return raw;
    float4 v = float4(raw);
    float4 out = float4(0.0f);
    if (gc + 0u < obs_dim) out.x = clamp((v.x - rms_mean[gc + 0u]) * rms_inv_std[gc + 0u], -10.0f, 10.0f);
    if (gc + 1u < obs_dim) out.y = clamp((v.y - rms_mean[gc + 1u]) * rms_inv_std[gc + 1u], -10.0f, 10.0f);
    if (gc + 2u < obs_dim) out.z = clamp((v.z - rms_mean[gc + 2u]) * rms_inv_std[gc + 2u], -10.0f, 10.0f);
    if (gc + 3u < obs_dim) out.w = clamp((v.w - rms_mean[gc + 3u]) * rms_inv_std[gc + 3u], -10.0f, 10.0f);
    return half4(out);
}

static inline void fz_sample_from_head_outputs(
    thread const float*    head_out,
    device const float*    log_std_buf,
    device const uint8_t*  action_masks,
    device Pcg32*          rngs,
    device void*           actions_raw,
    device float*          logprobs,
    device float*          values,
    float                  val,
    uint                   b,
    constant SampleParams& p
) {
    Pcg32 rng = rngs[b];
    if (mp_is_continuous(p.action_type)) {
        uint D = p.action_branches;
        bool squashed = (p.action_type == ACT_CONTINUOUS_TANH);
        device float* act_f = (device float*)actions_raw + b * D;
        float total_lp = 0.0f;
        const float half_log_2pi = 0.9189385332f;
        for (uint d = 0u; d < D; ++d) {
            float mu = head_out[d];
            float ls = clamp(log_std_buf[d], -4.0f, 1.5f);
            float std_v = exp(ls);
            float z = 0.0f;
            if (p.deterministic == 0u) {
                float u1 = max(pcg32_uniform(&rng), 1e-7f);
                float u2 = pcg32_uniform(&rng);
                z = sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);
            }
            float pre_a = mu + std_v * z;
            if (squashed) {
                pre_a = clamp(pre_a, -5.0f, 5.0f);
                float a = tanh(pre_a);
                float u_eff = (pre_a - mu) / std_v;
                float ax = fabs(pre_a);
                float log_det = 2.0f * (0.69314718056f - ax - log(1.0f + exp(-2.0f * ax)));
                act_f[d] = a;
                total_lp += -0.5f * u_eff * u_eff - ls - half_log_2pi - log_det;
            } else {
                act_f[d] = pre_a;
                total_lp += -0.5f * z * z - ls - half_log_2pi;
            }
        }
        rngs[b] = rng;
        logprobs[b] = total_lp;
        if (p.skip_value == 0u) values[b] = val;
    } else {
        uint K = p.action_branches;
        uint O = p.actor_out_dim;
        device int32_t* act_i = (device int32_t*)actions_raw + b * K;
        uint off = 0u;
        float total_lp = 0.0f;
        for (uint br = 0u; br < K; ++br) {
            uint bs = p.branch_sizes[br];
            bool any_legal = false;
            if (p.use_action_mask != 0u) {
                for (uint a = 0u; a < bs; ++a) {
                    if (action_masks[b * O + off + a] != 0u) { any_legal = true; break; }
                }
            }
            bool apply_mask = (p.use_action_mask != 0u) && any_legal;

            float max_l = -1e30f;
            uint argmax = 0u;
            for (uint a = 0u; a < bs; ++a) {
                if (apply_mask && action_masks[b * O + off + a] == 0u) continue;
                float v = head_out[off + a];
                if (v > max_l) { max_l = v; argmax = a; }
            }
            float sum_e = 0.0f;
            float probs[MAX_ACT_HEAD_DIM];
            for (uint a = 0u; a < bs; ++a) {
                bool legal = !apply_mask || (action_masks[b * O + off + a] != 0u);
                float e = legal ? exp(head_out[off + a] - max_l) : 0.0f;
                probs[a] = e;
                sum_e += e;
            }
            float lse = max_l + log(sum_e);
            uint chosen = argmax;
            if (p.deterministic == 0u) {
                float inv_s = 1.0f / sum_e;
                float u = pcg32_uniform(&rng);
                float cdf = 0.0f;
                for (uint a = 0u; a < bs; ++a) {
                    if (probs[a] <= 0.0f) continue;
                    cdf += probs[a] * inv_s;
                    if (u < cdf) { chosen = a; break; }
                }
            }
            act_i[br] = (int32_t)chosen;
            total_lp += head_out[off + chosen] - lse;
            off += bs;
        }
        rngs[b] = rng;
        logprobs[b] = total_lp;
        if (p.skip_value == 0u) values[b] = val;
    }
}

// Pure scalar-register discrete categorical sampler for O <= 4 unmasked actions: zero thread-local arrays, bit-exact
// with sample_from_head_outputs.
static inline void fz_sample_discrete4(
    float h0, float h1, float h2, float h3, float val, uint b, uint O,
    constant SampleParams& p,
    device Pcg32*          rngs,
    device int32_t*        actions,
    device float*          logprobs,
    device float*          values
) {
    Pcg32 rng = rngs[b];
    float max_l = h0;
    uint argmax = 0u;
    if (O > 1u && h1 > max_l) { max_l = h1; argmax = 1u; }
    if (O > 2u && h2 > max_l) { max_l = h2; argmax = 2u; }
    if (O > 3u && h3 > max_l) { max_l = h3; argmax = 3u; }

    const float e0 = exp(h0 - max_l);
    const float e1 = (O > 1u) ? exp(h1 - max_l) : 0.0f;
    const float e2 = (O > 2u) ? exp(h2 - max_l) : 0.0f;
    const float e3 = (O > 3u) ? exp(h3 - max_l) : 0.0f;

    float sum_e = e0;
    if (O > 1u) sum_e += e1;
    if (O > 2u) sum_e += e2;
    if (O > 3u) sum_e += e3;

    const float lse = max_l + log(sum_e);
    uint chosen = argmax;
    if (p.deterministic == 0u) {
        const float inv_s = 1.0f / sum_e;
        const float u = pcg32_uniform(&rng);
        float cdf = e0 * inv_s;
        if (u < cdf) {
            chosen = 0u;
        } else if (O > 1u) {
            cdf += e1 * inv_s;
            if (u < cdf) {
                chosen = 1u;
            } else if (O > 2u) {
                cdf += e2 * inv_s;
                if (u < cdf) {
                    chosen = 2u;
                } else if (O > 3u) {
                    cdf += e3 * inv_s;
                    if (u < cdf) chosen = 3u;
                }
            }
        }
    }
    const float chosen_h = (chosen == 0u) ? h0 : ((chosen == 1u) ? h1 : ((chosen == 2u) ? h2 : h3));
    actions[b] = (int32_t)chosen;
    rngs[b] = rng;
    logprobs[b] = chosen_h - lse;
    if (p.skip_value == 0u) values[b] = val;
}

static inline void mingru_fused_rollout_trunk_h32_f16(
    device const half*          obs,
    device const half*          weights_f16,
    device const float*         weights_f32,
    device const float*         done,
    device const half*          h_prev,
    device half*                h_new,
    device half*                x_out,
    device const float*         rms_mean,
    device const float*         rms_inv_std,
    constant FusedMinGRUParams& fp,
    threadgroup half*           sX,
    threadgroup half*           sW,
    uint m0, uint sgid, uint lid, uint lane, bool write_x_out, bool allow_obs_rms
) {
    const uint B    = fp.B;
    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint row  = sgid * 8u + fr_r;
    const uint b    = m0 + row;

    simdgroup_float8x8 acc[12];

    // 1. Encoder: sX[64, 32] = SiLU(obs[m0 .. m0 + 63, :] @ W_enc^T + b_enc)
    // Double-wide k0 += 64 staging (sEObs[64][68] + sEWe[32][68] = 13,056 B aliasing sX+sW before sX is written),
    // cutting encoder threadgroup_barriers in half (8 -> 4 for K=128) while preserving exact sequential MMA order.
    {
        threadgroup half* sEObs = sX;
        threadgroup half* sEWe  = sX + 64u * 68u;
        for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const half* W_enc = weights_f16 + fp.w_enc_off;
        const uint K = fp.K;
        for (uint k0 = 0u; k0 < K; k0 += 64u) {
            #pragma unroll
            for (uint idx = lid; idx < 1024u; idx += 256u) {
                const uint r  = idx >> 4;
                const uint c4 = (idx & 15u) * 4u;
                const uint gc = k0 + c4;
                *(threadgroup half4*)(sEObs + r * 68u + c4) =
                    fz_load_obs4(obs, rms_mean, rms_inv_std, m0 + r, gc, B, fp.obs_dim, K,
                                 allow_obs_rms ? fp.use_obs_rms : 0u);
            }
            #pragma unroll
            for (uint idx = lid; idx < 512u; idx += 256u) {
                const uint r  = idx >> 4;
                const uint c4 = (idx & 15u) * 4u;
                const uint gc = k0 + c4;
                *(threadgroup half4*)(sEWe + r * 68u + c4) =
                    (gc < K) ? *(device const half4*)(W_enc + (size_t)r * K + gc) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_end = min(64u, K - k0);
            for (uint kk = 0u; kk < k_end; kk += 8u) {
                simdgroup_half8x8 af, bf[4];
                simdgroup_load(af, sEObs + (sgid * 8u) * 68u + kk, 68u);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sEWe + (j * 8u) * 68u + kk, 68u, 0, true);
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[j], af, bf[j], acc[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device const float* b_enc = weights_f32 + fp.b_enc_off;
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c = j * 8u + fr_c;
            const float2 u = reinterpret_cast<thread float2&>(acc[j].thread_elements()) + float2(b_enc[c], b_enc[c + 1u]);
            *(threadgroup half2*)(sX + row * 36u + c) = half2(u * fz_sigmoid2(u));
        }
    }

    // 2. MinGRU + highway layers. proj[64, 96] = sX @ W_blk^T stays in the accumulators.
    const bool is_done = (b < B) && (done[b] != 0.0f);
    for (uint l = 0u; l < fp.num_layers; ++l) {
        for (uint j = 0u; j < 12u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const half* W_blk = weights_f16 + fp.w_blk_off[l];
        for (uint idx = lid; idx < 768u; idx += 256u) {
            *(threadgroup half4*)(sW + (idx >> 3) * 36u + (idx & 7u) * 4u) =
                *(device const half4*)(W_blk + (size_t)(idx >> 3) * 32u + (idx & 7u) * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the weights, and the last layer's writes to sX

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 af;
            simdgroup_load(af, sX + (sgid * 8u) * 36u + kk, 36u);
            for (uint j = 0u; j < 12u; ++j) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, sW + (j * 8u) * 36u + kk, 36u, 0, true);
                simdgroup_multiply_accumulate(acc[j], af, bf, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every read of sX and sW is done

        device const float* b_blk = weights_f32 + fp.b_blk_off[l];
        const size_t h_base = (size_t)l * fp.h_layer_stride + (size_t)b * 32u;
        const bool   last   = (l + 1u == fp.num_layers);
        if (fp.rms_norm != 0u) {
            float2 u_rms[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint   c  = j * 8u + fr_c;
                const float2 pz = float2(half2(reinterpret_cast<thread float2&>(acc[j].thread_elements())));
                const float2 ph = float2(half2(reinterpret_cast<thread float2&>(acc[4u + j].thread_elements())));
                const float2 pg = float2(half2(reinterpret_cast<thread float2&>(acc[8u + j].thread_elements())));
                const float2 z       = fz_sigmoid2(pz + float2(b_blk[c], b_blk[c + 1u]));
                const float2 h_tilde = mp_gru_tanh(ph + float2(b_blk[32u + c], b_blk[33u + c]));
                const float2 g_q     = float2(half2(fz_sigmoid2(pg + float2(b_blk[64u + c], b_blk[65u + c]))));
                float2 h_in = float2(0.0f);
                if (b < B && !is_done) h_in = float2(*(device const half2*)(h_prev + h_base + c));
                const half2  h_q   = half2(fma(1.0f - z, h_in, z * h_tilde));
                const float2 x_old = float2(*(threadgroup half2*)(sX + row * 36u + c));
                u_rms[j] = g_q * float2(h_q) + (1.0f - g_q) * x_old;
                if (b < B) *(device half2*)(h_new + h_base + c) = h_q;
            }
            const float inv_rms = fz_rmsnorm_inv_rms(u_rms);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint  c     = j * 8u + fr_c;
                const half2 x_new = half2(u_rms[j] * inv_rms);
                *(threadgroup half2*)(sX + row * 36u + c) = x_new;
                if (b < B && last && write_x_out) *(device half2*)(x_out + (size_t)b * 32u + c) = x_new;
            }
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                const uint   c  = j * 8u + fr_c;
                const float2 pz = float2(half2(reinterpret_cast<thread float2&>(acc[j].thread_elements())));
                const float2 ph = float2(half2(reinterpret_cast<thread float2&>(acc[4u + j].thread_elements())));
                const float2 pg = float2(half2(reinterpret_cast<thread float2&>(acc[8u + j].thread_elements())));
                const float2 z       = fz_sigmoid2(pz + float2(b_blk[c], b_blk[c + 1u]));
                const float2 h_tilde = mp_gru_tanh(ph + float2(b_blk[32u + c], b_blk[33u + c]));
                const float2 g       = fz_sigmoid2(pg + float2(b_blk[64u + c], b_blk[65u + c]));
                float2 h_in = float2(0.0f);
                if (b < B && !is_done) h_in = float2(*(device const half2*)(h_prev + h_base + c));
                const float2 h_val = (1.0f - z) * h_in + z * h_tilde;
                const float2 x_old = float2(*(threadgroup half2*)(sX + row * 36u + c));
                const half2  x_new = half2(g * h_val + (1.0f - g) * x_old);
                *(threadgroup half2*)(sX + row * 36u + c) = x_new;
                if (b < B) {
                    *(device half2*)(h_new + h_base + c) = half2(h_val);
                    if (last && write_x_out) *(device half2*)(x_out + (size_t)b * 32u + c) = x_new;
                }
            }
        }
    }
}

// ============================================================================
// MinGRU rollout body, hidden size 32: encoder and every MinGRU + highway layer for 64 envs per threadgroup, in
// one dispatch.
// ============================================================================
kernel void mingru_fused_rollout_h32_f16(
    device const half*          obs         [[buffer(0)]],
    device const half*          weights_f16 [[buffer(1)]],
    device const float*         weights_f32 [[buffer(2)]],
    device const float*         done        [[buffer(3)]],
    device const half*          h_prev      [[buffer(4)]],
    device half*                h_new       [[buffer(5)]],
    device half*                x_out       [[buffer(6)]],
    constant FusedMinGRUParams& fp          [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m0 = tgid * 64u;
    if (m0 >= fp.B) return;

    // 13,056 B (12.75 KB <= 16 KB -> 2 TGs/core on M4): holds double-wide encoder staging [64+32, 68] then sX + sW
    threadgroup float4 sBuf4[816];
    threadgroup half*  sX = (threadgroup half*)sBuf4;
    threadgroup half*  sW = (threadgroup half*)(sBuf4 + 288);

    mingru_fused_rollout_trunk_h32_f16(obs, weights_f16, weights_f32, done, h_prev, h_new, x_out, nullptr, nullptr,
                                       fp, sX, sW, m0, sgid, lid, lane, true, false);
}

// ============================================================================
// MinGRU rollout body + Actor/Critic heads + PCG32 sampling (or Critic bootstrap) in ONE dispatch.
// Eliminates r_buf_a DRAM writes/reads and replaces the 131,072-thread heads_sample_rollout_f16 kernel with an
// in-SRAM epilogue that matches its simd_sum reduction order and sampling bit for bit, executing 8 envs in parallel
// across lanes 0..7 of each simdgroup.
// ============================================================================
kernel void mingru_fused_rollout_sample_h32_f16(
    device const half*          obs          [[buffer(0)]],
    device const half*          weights_f16  [[buffer(1)]],
    device const float*         weights_f32  [[buffer(2)]],
    device const float*         done         [[buffer(3)]],
    device const half*          h_prev       [[buffer(4)]],
    device half*                h_new        [[buffer(5)]],
    device const float*         rms_mean     [[buffer(6)]],
    device const float*         rms_inv_std  [[buffer(7)]],
    device Pcg32*               rngs         [[buffer(8)]],
    device void*                actions      [[buffer(9)]],
    device float*               logprobs     [[buffer(10)]],
    device float*               values       [[buffer(11)]],
    device const uint8_t*       action_masks [[buffer(12)]],
    constant FusedMinGRUParams& fp           [[buffer(13)]],
    constant SampleParams&      sp           [[buffer(14)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint B  = fp.B;
    const uint m0 = tgid * 64u;
    if (m0 >= B) return;

    threadgroup float4 sBuf4[816];
    threadgroup half*  sX = (threadgroup half*)sBuf4;
    threadgroup half*  sW = (threadgroup half*)(sBuf4 + 288);

    mingru_fused_rollout_trunk_h32_f16(obs, weights_f16, weights_f32, done, h_prev, h_new, nullptr, rms_mean,
                                       rms_inv_std, fp, sX, sW, m0, sgid, lid, lane, false, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Actor & Critic Heads + PCG32 Sample (or Critic Bootstrap) directly from sX!
    const bool  use_hl = (sp.hl_gauss != 0u);
    const uint  fq_c   = lane >> 2;
    const uint  fr_c_h = ((fq_c & 2u) << 1) + ((lane & 1u) << 1);
    float       hl_val = 0.0f;
    if (use_hl) {
        const float v_row = fz_hl_gauss_eval_sX(sX, weights_f16 + fp.w_crt_off, weights_f32 + fp.b_crt_off, sgid, fr_c_h);
        hl_val = simd_shuffle(v_row, fz_lane_of(min(lane, 7u), 0u));
    }
    const float wc = use_hl ? 0.0f : float((weights_f16 + fp.w_crt_off)[lane]);
    const float bc = use_hl ? 0.0f : weights_f32[fp.b_crt_off];
    const uint  eb = m0 + sgid * 8u + lane;

    if (fp.boot_only != 0u) {
        float my_val = hl_val;
        if (!use_hl) {
            for (uint r = 0u; r < 8u; ++r) {
                const float xv = float(sX[(sgid * 8u + r) * 36u + lane]);
                const float sv = simd_sum(xv * wc) + bc;
                if (lane == r) my_val = sv;
            }
            if (sp.use_symlog != 0u) my_val = fz_symexp(my_val);
        }
        if (lane < 8u && eb < B) {
            values[eb] = my_val;
        }
        return;
    }

    const uint O = sp.actor_out_dim;
    device const half*  W_act = weights_f16 + fp.w_act_off;
    device const float* b_act = weights_f32 + fp.b_act_off;

    if (O <= 4u && !mp_is_continuous(sp.action_type) && sp.action_branches == 1u && sp.use_action_mask == 0u) {
        const float wa0 = (0u < O) ? float(W_act[0u * 32u + lane]) : 0.0f;
        const float wa1 = (1u < O) ? float(W_act[1u * 32u + lane]) : 0.0f;
        const float wa2 = (2u < O) ? float(W_act[2u * 32u + lane]) : 0.0f;
        const float wa3 = (3u < O) ? float(W_act[3u * 32u + lane]) : 0.0f;
        const float ba0 = (0u < O) ? b_act[0u] : 0.0f;
        const float ba1 = (1u < O) ? b_act[1u] : 0.0f;
        const float ba2 = (2u < O) ? b_act[2u] : 0.0f;
        const float ba3 = (3u < O) ? b_act[3u] : 0.0f;

        float my_val = hl_val, h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            const float xv = float(sX[(sgid * 8u + r) * 36u + lane]);
            const float sv = use_hl ? 0.0f : (simd_sum(xv * wc) + bc);
            const float s0 = simd_sum(xv * wa0) + ba0;
            const float s1 = (1u < O) ? (simd_sum(xv * wa1) + ba1) : 0.0f;
            const float s2 = (2u < O) ? (simd_sum(xv * wa2) + ba2) : 0.0f;
            const float s3 = (3u < O) ? (simd_sum(xv * wa3) + ba3) : 0.0f;
            if (lane == r) {
                if (!use_hl) my_val = sv;
                h0 = s0; h1 = s1; h2 = s2; h3 = s3;
            }
        }
        if (lane < 8u && eb < B) {
            if (!use_hl && sp.use_symlog != 0u) my_val = fz_symexp(my_val);
            fz_sample_discrete4(h0, h1, h2, h3, my_val, eb, O, sp, rngs, (device int32_t*)actions, logprobs, values);
        }
        return;
    }

    float my_val = hl_val;
    if (!use_hl) {
        for (uint r = 0u; r < 8u; ++r) {
            const float xv = float(sX[(sgid * 8u + r) * 36u + lane]);
            const float sv = simd_sum(xv * wc) + bc;
            if (lane == r) my_val = sv;
        }
        if (sp.use_symlog != 0u) my_val = fz_symexp(my_val);
    }

    float my_head[MAX_ACT_HEAD_DIM];
    for (uint c0 = 0u; c0 < O; c0 += 8u) {
        const uint cnt = min(8u, O - c0);
        float wa[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint j = 0u; j < cnt; ++j) wa[j] = float(W_act[(c0 + j) * 32u + lane]);
        for (uint r = 0u; r < 8u; ++r) {
            const float xv = float(sX[(sgid * 8u + r) * 36u + lane]);
            for (uint j = 0u; j < cnt; ++j) {
                const float sa = simd_sum(xv * wa[j]) + b_act[c0 + j];
                if (lane == r) my_head[c0 + j] = sa;
            }
        }
    }
    if (lane < 8u && eb < B) {
        fz_sample_from_head_outputs(my_head, weights_f32 + fp.log_std_off, action_masks, rngs, actions, logprobs,
                                    values, my_val, eb, sp);
    }
}

// ============================================================================
// MinGRU training forward up to the heads, hidden size 32: encoder, and every layer's projection, scan over time
// and highway mix, for 64 rows per threadgroup, in one dispatch. A threadgroup holds 64 / T whole sequences
// (T = 8, 16, 32 or 64 steps), so the scan over time stays inside it.
//
// It writes what the backward pass reads (encoder pre-activation, every layer's input, projection and state)
// and never reads them back: the layer inputs stay in threadgroup memory and the projections in registers.
//
// With fp.gather set (--fused-gather) it also does the minibatch's gather of observations: each row's observation
// comes from the rollout's storage, through `perm`, and the copy goes to the minibatch's observation tensor for
// the encoder's backward pass. The values are the ones gather_minibatch_obs_f16 would have copied.
//
// The arithmetic repeats the unfused kernels step for step (sgm_64x64_bias_silu_f16, sgm_64x64_linear_f16,
// mingru_highway_scan_fwd_f16), including the state carried over time in fp32, and every tensor comes out bit for
// bit the same. The scan is what makes that delicate: its loop over time must hold the same statements as the
// unfused kernel's, the sigmoid and the tanh included. With the gates computed ahead of the loop, or with the
// loop unrolled, the state update is compiled with different rounding and about 1 state in 8,000 lands one
// half-float step away.
//
// Rows are time-major in device memory (row = t * MB + b). In the threadgroup, row = sequence * T + t. Each thread
// adds the biases to its own row's projection. Then one thread per sequence and pair of columns walks the T
// steps, reading those sums from threadgroup memory and leaving the state there for the row's threads to mix and
// store.
// Threadgroup memory, 28,160 bytes: sX [64][36] half, sW [96][36] half (as in the rollout kernel), sU [64][32]
// float (the update gate before its sigmoid, then the state), sC [64][32] float (the candidate state before its
// tanh), sDone [64] uint.
// ============================================================================
kernel void mingru_fused_train_fwd_h32_f16(
    device half*                  act         [[buffer(0)]],
    device const half*            weights_f16 [[buffer(1)]],
    device const float*           weights_f32 [[buffer(2)]],
    device const float*           dones       [[buffer(3)]],
    constant FusedTrainFwdParams& fp          [[buffer(4)]],
    device const half*            obs_src     [[buffer(5)]],
    device const uint*            perm        [[buffer(6)]],
    device float*                 values      [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint MB  = fp.MB, T = fp.T;
    const uint cps = T >> 3;      // 8-step chunks per sequence
    const uint spt = 64u / T;     // sequences per threadgroup
    const uint b0  = tgid * spt;
    if (b0 >= MB) return;

    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint row  = sgid * 8u + fr_r;          // this thread's row of the threadgroup's 64
    const uint seq  = sgid / cps;                // its sequence within the threadgroup
    const uint chunk = sgid % cps;               // its 8-step chunk of that sequence
    const uint b    = b0 + seq;
    const bool live = b < MB;
    const size_t gr = (size_t)(chunk * 8u + fr_r) * MB + b;   // its row in device memory

    threadgroup float4 sBuf4[1760];
    threadgroup half*  sX    = (threadgroup half*)sBuf4;
    threadgroup half*  sW    = (threadgroup half*)(sBuf4 + 288);
    threadgroup half*  sWe   = sW + 64u * 36u;
    threadgroup float* sU    = (threadgroup float*)(sBuf4 + 720);
    threadgroup float* sC    = (threadgroup float*)(sBuf4 + 1232);
    threadgroup uint*  sDone = (threadgroup uint*)(sBuf4 + 1744);

    simdgroup_float8x8 acc[12];

    // 1. Encoder: sX[64, 32] = SiLU(obs rows @ W_enc^T + b_enc); the pre-activation and the output go to device.
    {
        for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device half*       obs   = act + fp.obs_off;
        device const half* W_enc = weights_f16 + fp.w_enc_off;
        const uint K = fp.K;
        // Each thread brings two blocks of 4 values per group of 32 columns: rows lid / 8 and lid / 8 + 32. Where
        // those rows are, in the minibatch's tensor and (--fused-gather) in the rollout's storage, is fixed here.
        const bool gather = fp.gather != 0u;
        size_t at[2], from[2];
        bool   in_mb[2];
        for (uint i = 0u; i < 2u; ++i) {
            const uint r  = (lid >> 3) + i * 32u;
            const uint rb = b0 + r / T;
            in_mb[i] = rb < MB;
            at[i]    = ((size_t)(r % T) * MB + rb) * K;
            from[i]  = (gather && in_mb[i]) ? ((size_t)(r % T) * fp.src_envs + perm[rb]) * K : 0u;
        }
        for (uint k0 = 0u; k0 < K; k0 += 32u) {
            const uint gc = k0 + (lid & 7u) * 4u;
            // Both loads before either store: a store to device memory between them would make the second wait.
            half4 v[2];
            for (uint i = 0u; i < 2u; ++i) {
                v[i] = half4(0.0h);
                if (in_mb[i] && gc < K) {
                    v[i] = gather ? *(device const half4*)(obs_src + from[i] + gc) : *(device const half4*)(obs + at[i] + gc);
                }
            }
            for (uint i = 0u; i < 2u; ++i) {
                if (gather && in_mb[i] && gc < K) *(device half4*)(obs + at[i] + gc) = v[i];
                *(threadgroup half4*)(sW + ((lid >> 3) + i * 32u) * 36u + (lid & 7u) * 4u) = v[i];
            }
            {
                const uint r  = lid >> 3;
                const uint gc = k0 + (lid & 7u) * 4u;
                *(threadgroup half4*)(sWe + r * 36u + (lid & 7u) * 4u) =
                    (gc < K) ? *(device const half4*)(W_enc + (size_t)r * K + gc) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_end = min(32u, K - k0);
            for (uint kk = 0u; kk < k_end; kk += 8u) {
                simdgroup_half8x8 af, bf[4];
                simdgroup_load(af, sW + (sgid * 8u) * 36u + kk, 36u);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sWe + (j * 8u) * 36u + kk, 36u, 0, true);
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[j], af, bf[j], acc[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device const float* b_enc = weights_f32 + fp.b_enc_off;
        device half* enc_u = act + fp.enc_u_off;
        device half* x0    = act + fp.x_off[0];
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c   = j * 8u + fr_c;
            const float2 raw = reinterpret_cast<thread float2&>(acc[j].thread_elements());
            const float2 u   = raw + float2(b_enc[c], b_enc[c + 1u]);
            const half2  x   = half2(u * fz_sigmoid2(u));
            *(threadgroup half2*)(sX + row * 36u + c) = x;
            if (live) {
                *(device half2*)(enc_u + gr * 32u + c) = half2(raw);
                *(device half2*)(x0 + gr * 32u + c)    = x;
            }
        }
    }

    // 2. MinGRU + highway layers.
    const bool is_done = live && (dones[gr] != 0.0f);
    if (fr_c == 0u) sDone[row] = is_done ? 1u : 0u;  // one thread per row; read after the barriers below
    for (uint l = 0u; l < fp.num_layers; ++l) {
        for (uint j = 0u; j < 12u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const half* W_blk = weights_f16 + fp.w_blk_off[l];
        for (uint idx = lid; idx < 768u; idx += 256u) {
            *(threadgroup half4*)(sW + (idx >> 3) * 36u + (idx & 7u) * 4u) =
                *(device const half4*)(W_blk + (size_t)(idx >> 3) * 32u + (idx & 7u) * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the weights, and the last layer's writes to sX

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 af;
            simdgroup_load(af, sX + (sgid * 8u) * 36u + kk, 36u);
            for (uint j = 0u; j < 12u; ++j) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, sW + (j * 8u) * 36u + kk, 36u, 0, true);
                simdgroup_multiply_accumulate(acc[j], af, bf, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every read of sX and sW is done

        // This thread's row: the projection rounded to half as the device copy is, plus the biases.
        device const float* b_blk = weights_f32 + fp.b_blk_off[l];
        device half* proj = act + fp.proj_off[l];
        float2 g[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint  c  = j * 8u + fr_c;
            const half2 pz = half2(reinterpret_cast<thread float2&>(acc[j].thread_elements()));
            const half2 ph = half2(reinterpret_cast<thread float2&>(acc[4u + j].thread_elements()));
            const half2 pg = half2(reinterpret_cast<thread float2&>(acc[8u + j].thread_elements()));
            if (live) {
                *(device half2*)(proj + gr * 96u + c)       = pz;
                *(device half2*)(proj + gr * 96u + 32u + c) = ph;
                *(device half2*)(proj + gr * 96u + 64u + c) = pg;
            }
            *(threadgroup float2*)(sU + row * 32u + c) = float2(pz) + float2(b_blk[c], b_blk[c + 1u]);
            *(threadgroup float2*)(sC + row * 32u + c) = float2(ph) + float2(b_blk[32u + c], b_blk[33u + c]);
            g[j] = fz_sigmoid2(float2(pg) + float2(b_blk[64u + c], b_blk[65u + c]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every row's sums are in sU and sC

        // The scan over time: thread `lid` takes sequence lid / 16 and columns 2 * (lid % 16) and the next.
        if (lid < spt * 16u) {
            const uint scan_seq = lid >> 4;
            const uint scan_c   = (lid & 15u) << 1;
            const uint scan_b   = b0 + scan_seq;
            if (scan_b < MB) {
                float2 h_state = float2(*(device const half2*)(act + fp.h0_off[l] + (size_t)scan_b * 32u + scan_c));
                for (uint t = 0u; t < T; ++t) {
                    const uint   at      = (scan_seq * T + t) * 32u + scan_c;
                    const float2 h_in    = (sDone[scan_seq * T + t] != 0u) ? float2(0.0f) : h_state;
                    const float2 z       = fz_sigmoid2(*(threadgroup float2*)(sU + at));
                    const float2 h_tilde = mp_gru_tanh(*(threadgroup float2*)(sC + at));
                    h_state = (1.0f - z) * h_in + z * h_tilde;
                    *(threadgroup float2*)(sU + at) = h_state;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every row's state is in sU

        device half* mg    = act + fp.mg_off[l];
        device half* x_out = act + fp.x_off[l + 1u];
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c     = j * 8u + fr_c;
            const float2 h     = *(threadgroup float2*)(sU + row * 32u + c);
            const float2 x_old = float2(*(threadgroup half2*)(sX + row * 36u + c));
            const half2  x_new = half2(g[j] * h + (1.0f - g[j]) * x_old);
            *(threadgroup half2*)(sX + row * 36u + c) = x_new;
            if (live) {
                *(device half2*)(mg + gr * 32u + c)    = half2(h);
                *(device half2*)(x_out + gr * 32u + c) = x_new;
            }
        }
    }

    if (fp.do_critic != 0u) {
        device const half*  W_crt = weights_f16 + fp.w_crt_off;
        device const float* b_crt = weights_f32 + fp.b_crt_off;
        if (fp.hl_gauss != 0u) {
            const float v_hl = fz_hl_gauss_eval_sX(sX, W_crt, b_crt, sgid, fr_c);
            if (live && fr_c == 0u) values[gr] = v_hl;
        } else {
            float v = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                v += dot(float2(*(threadgroup half2*)(sX + row * 36u + c)), float2(*(device const half2*)(W_crt + c)));
            }
            v += simd_shuffle_xor(v, 1u);
            v += simd_shuffle_xor(v, 8u);
            if (live && fr_c == 0u) values[gr] = v + b_crt[0];
        }
    }
}

// ============================================================================
// MinGRU training backward, hidden size 32: one layer's scan over time, the gradient of its input, and its weight
// and bias gradients, in one dispatch. The unfused path takes four kernels for this and writes the gate gradients
// [N, 96] to device memory for two of them to read back; here they stay in threadgroup memory.
//
// A threadgroup walks `tiles_per_group` tiles of 64 rows, each 64 / T whole sequences laid out as in the training
// forward (a simdgroup owns 8 consecutive steps of one sequence). Its weight and bias gradient sums over all its
// tiles are one partial, and sgm_splitk_dw_reduce adds the partials.
//
// The result is not bit for bit the unfused kernels', for two reasons:
//   - The scan. The gradient carried back through time passes step t as carry -> (dfx + carry) * (1 - z) * keep,
//     an affine map. The unfused kernel applies the maps one after another. Here a simdgroup composes the maps of
//     its 8 steps in three rounds of lane shuffles, and the chunks of a sequence pass their maps through sMap.
//   - The sums. The weight and bias gradients add the same terms in a different order.
// Everything else follows the unfused kernels: values are rounded to half where they round them (the gate
// gradients, the highway's share of the input gradient, the output), and the bias gradient sums the gate
// gradients before that rounding, as the unfused scan does.
//
// Threadgroup memory, 26,368 bytes: sDP [64][100] half (the tile's gate gradients), sX [64][36] half (the layer's
// input), sW [96][36] half (its weights), sMap [8][16] float4 (each chunk's map, for each pair of columns). At the
// end the whole of it is sSum [64][96] float, for the bias gradient's sum over the tile's rows.
// ============================================================================
kernel void mingru_fused_train_bwd_h32_f16(
    device half*                  act         [[buffer(0)]],
    device const half*            weights_f16 [[buffer(1)]],
    device const float*           weights_f32 [[buffer(2)]],
    device const float*           dones       [[buffer(3)]],
    constant FusedTrainBwdParams& fp          [[buffer(4)]],
    device float*                 d_h0        [[buffer(5)]],
    device float*                 dw_part     [[buffer(6)]],
    device float*                 db_part     [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint MB  = fp.MB, T = fp.T;
    const uint cps = T >> 3;      // 8-step chunks per sequence
    const uint spt = 64u / T;     // sequences per tile

    const uint fq    = lane >> 2;
    const uint fr_r  = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c  = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint row   = sgid * 8u + fr_r;     // this thread's row of the tile's 64
    const uint seq   = sgid / cps;           // its sequence within the tile
    const uint chunk = sgid % cps;           // its 8-step chunk of that sequence
    const uint t     = chunk * 8u + fr_r;    // its step
    const uint nb    = sgid & 3u;            // weight gradient: this simdgroup's block of 8 input columns
    const uint mh    = (sgid >> 2) * 6u;     // and the first of its 6 blocks of 8 gate rows
    const ushort opaque_zero = (ushort)(fp.T >> 30);  // 0, but not to the compiler: see skip_bits below

    threadgroup float4  sBuf4[1648];
    threadgroup half*   sDP  = (threadgroup half*)sBuf4;
    threadgroup half*   sX   = (threadgroup half*)(sBuf4 + 800);
    threadgroup half*   sW   = (threadgroup half*)(sBuf4 + 1088);
    threadgroup float4* sMap = sBuf4 + 1520;

    device const half*  dy_in  = act + fp.dy_off;
    device const half*  x_in   = act + fp.x_off;
    device const half*  mg     = act + fp.mg_off;
    device const half*  proj   = act + fp.proj_off;
    device const half*  h0     = act + fp.h0_off;
    device const half*  enc_u  = act + fp.enc_u_off;
    device half*        out    = act + fp.out_off;
    device half*        d_proj = act + fp.d_proj_off;
    device const float* b_blk  = weights_f32 + fp.b_blk_off;
    device const float* b_enc  = weights_f32 + fp.b_enc_off;

    device const half* W_blk = weights_f16 + fp.w_blk_off;
    for (uint idx = lid; idx < 768u; idx += 256u) {  // read after the first tile's barriers
        *(threadgroup half4*)(sW + (idx >> 3) * 36u + (idx & 7u) * 4u) =
            *(device const half4*)(W_blk + (size_t)(idx >> 3) * 32u + (idx & 7u) * 4u);
    }

    simdgroup_float8x8 acc_w[6];
    for (uint i = 0u; i < 6u; ++i) acc_w[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float2 acc_b[12];  // this thread's row and columns over every tile: gates z, h and g, 4 pairs of columns each
    for (uint i = 0u; i < 12u; ++i) acc_b[i] = float2(0.0f);

    for (uint tile = tgid * fp.tiles_per_group; tile < (tgid + 1u) * fp.tiles_per_group; ++tile) {
        const uint b0 = tile * spt;
        if (b0 >= MB) break;
        const uint   b    = b0 + seq;
        const bool   live = b < MB;          // a row past the minibatch reads nothing and contributes zeros
        const size_t gr   = (size_t)t * MB + b;
        const float  keep = (live && dones[gr] != 0.0f) ? 0.0f : 1.0f;  // 0 where an episode ended before this step

        // 1. This thread's row: the gates, the gate gradients that do not need the scan, and the scan's maps.
        float2  base[4], carry_gain[4], kz[4], kh[4];
        // The highway's share of the input gradient, rounded to half as the unfused kernels' copy in device
        // memory is. Fast math drops the rounding of a value that stays in a register (the sum below then
        // differs by one half-float step in a quarter of the outputs), so the half's bits are kept, passed
        // through an exclusive-or with a zero the compiler cannot see.
        ushort2 skip_bits[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            half2  xh = half2(0.0h);
            float2 dy_t = float2(0.0f), fx_t = float2(0.0f), h_prev = float2(0.0f);
            float2 uz = float2(0.0f), uh = float2(0.0f), ug = float2(0.0f);
            if (live) {
                dy_t   = float2(*(device const half2*)(dy_in + gr * 32u + c));
                xh     = *(device const half2*)(x_in + gr * 32u + c);
                fx_t   = float2(*(device const half2*)(mg + gr * 32u + c));
                h_prev = (t == 0u) ? float2(*(device const half2*)(h0 + (size_t)b * 32u + c))
                                   : float2(*(device const half2*)(mg + (gr - MB) * 32u + c));
                uz = float2(*(device const half2*)(proj + gr * 96u + c))       + float2(b_blk[c], b_blk[c + 1u]);
                uh = float2(*(device const half2*)(proj + gr * 96u + 32u + c)) + float2(b_blk[32u + c], b_blk[33u + c]);
                ug = float2(*(device const half2*)(proj + gr * 96u + 64u + c)) + float2(b_blk[64u + c], b_blk[65u + c]);
            }
            const float2 x_t = float2(xh);
            const float2 g   = fz_sigmoid2(ug);
            const float2 dfx = dy_t * g;
            skip_bits[j] = as_type<ushort2>(half2(dy_t * (1.0f - g))) ^ ushort2(opaque_zero);
            const float2 dg_logit = dy_t * (fx_t - x_t) * g * (1.0f - g);
            acc_b[8u + j] += dg_logit;
            const float2 h_in     = h_prev * keep;
            const float2 z        = fz_sigmoid2(uz);
            const float2 h_tilde  = mp_gru_tanh(uh);

            // This step's map of the carried gradient, carry -> A * carry + B, then the map of this step and
            // every later step of its chunk: three rounds, each composing with the lane 1, 2 and 4 steps on.
            float2 A = (1.0f - z) * keep;
            float2 B = A * dfx;
            for (uint d = 1u; d < 8u; d <<= 1) {
                const ushort from  = fz_lane_of(min(fr_r + d, 7u), fr_c >> 1);
                const float2 A_far = simd_shuffle(A, from);
                const float2 B_far = simd_shuffle(B, from);
                if (fr_r + d < 8u) {
                    B = A * B_far + B;
                    A = A * A_far;
                }
            }
            // What reaches this step is the next step's map of the carry that enters the chunk.
            const ushort next   = fz_lane_of(min(fr_r + 1u, 7u), fr_c >> 1);
            const float2 A_next = simd_shuffle(A, next);
            const float2 B_next = simd_shuffle(B, next);
            carry_gain[j] = (fr_r < 7u) ? A_next : float2(1.0f);
            base[j]       = dfx + ((fr_r < 7u) ? B_next : float2(0.0f));
            if (fr_r == 0u) sMap[sgid * 16u + (c >> 1)] = float4(A, B);  // the whole chunk's map

            kz[j] = (h_tilde - h_in) * z * (1.0f - z);
            kh[j] = z * (1.0f - h_tilde * h_tilde);
            *(threadgroup half2*)(sDP + row * 100u + 64u + c) = half2(dg_logit);
            *(threadgroup half2*)(sX + row * 36u + c)         = xh;
            if (live && fp.keep_d_proj != 0u) *(device half2*)(d_proj + gr * 96u + 64u + c) = half2(dg_logit);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every chunk's map is in sMap

        // 2. The carry entering this thread's chunk, then the gate gradients that needed it.
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            float2 carry = float2(0.0f);
            for (uint later = cps - 1u; later > chunk; --later) {  // the sequence's last chunk first
                const float4 m = sMap[(seq * cps + later) * 16u + (c >> 1)];
                carry = m.xy * carry + m.zw;
            }
            const float2 dh       = base[j] + carry_gain[j] * carry;
            const float2 dz_logit = dh * kz[j];
            const float2 dh_raw   = dh * kh[j];
            acc_b[j]      += dz_logit;
            acc_b[4u + j] += dh_raw;
            *(threadgroup half2*)(sDP + row * 100u + c)       = half2(dz_logit);
            *(threadgroup half2*)(sDP + row * 100u + 32u + c) = half2(dh_raw);
            if (live && fp.keep_d_proj != 0u) {
                *(device half2*)(d_proj + gr * 96u + c)       = half2(dz_logit);
                *(device half2*)(d_proj + gr * 96u + 32u + c) = half2(dh_raw);
            }
            if (live && t == 0u) {  // what the sequence's first step passes on is the initial state's gradient
                const float4 m = sMap[sgid * 16u + (c >> 1)];
                *(device float2*)(d_h0 + (size_t)b * 32u + c) = m.xy * carry + m.zw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the tile's sDP and sX are whole (and sW, the first time)

        // 3. The gradient of the layer's input for this simdgroup's 8 rows: sDP[8, 96] @ W[96, 32].
        simdgroup_float8x8 acc_x[4];
        for (uint j = 0u; j < 4u; ++j) acc_x[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < 96u; kk += 8u) {
            simdgroup_half8x8 af;
            simdgroup_load(af, sDP + (sgid * 8u) * 100u + kk, 100u);
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, sW + kk * 36u + j * 8u, 36u);
                simdgroup_multiply_accumulate(acc_x[j], af, bf, acc_x[j]);
            }
        }
        // 4. The weight gradient's share of this tile, sDP[64, 96]^T @ sX[64, 32], for this simdgroup's 6 blocks.
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 bf;
            simdgroup_load(bf, sX + kk * 36u + nb * 8u, 36u);
            for (uint i = 0u; i < 6u; ++i) {
                simdgroup_half8x8 af;
                simdgroup_load(af, sDP + kk * 100u + (mh + i) * 8u, 100u, 0, true);
                simdgroup_multiply_accumulate(acc_w[i], af, bf, acc_w[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every read of sDP and sX is done before the next tile

        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            float2 v = reinterpret_cast<thread float2&>(acc_x[j].thread_elements()) + float2(as_type<half2>(skip_bits[j]));
            if (live && fp.to_encoder != 0u) {  // through the encoder's SiLU
                const float2 u = float2(*(device const half2*)(enc_u + gr * 32u + c)) + float2(b_enc[c], b_enc[c + 1u]);
                const float2 s = fz_sigmoid2(u);
                v = v * s * (1.0f + u * (1.0f - s));
            }
            if (live) *(device half2*)(out + gr * 32u + c) = half2(v);
        }
    }

    // This threadgroup's partial: the weight gradient [96, 32], and the bias gradient [96], each column summed over
    // the 64 rows of the threads that hold it.
    device float* w_part = dw_part + (size_t)tgid * 3072u;
    for (uint i = 0u; i < 6u; ++i) simdgroup_store(acc_w[i], w_part + (mh + i) * 256u + nb * 8u, 32u);

    threadgroup float* sSum = (threadgroup float*)sBuf4;
    for (uint i = 0u; i < 12u; ++i) {
        *(threadgroup float2*)(sSum + row * 96u + (i >> 2) * 32u + (i & 3u) * 8u + fr_c) = acc_b[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 96u) {
        float sum = 0.0f;
        for (uint r = 0u; r < 64u; ++r) sum += sSum[r * 96u + lid];
        db_part[(size_t)tgid * 96u + lid] = sum;
    }
}

// Rollout stores h as half after each step. Rounding breaks the affine scan's
// associativity, so RMSNorm has to pass the rounded value to the next row.
// Each SIMD group owns eight steps. Only its final state crosses groups.
static inline void fz_rmsnorm_scan(thread const float2 (&A)[4], thread float2 (&B)[4],
                                   threadgroup half2* carry, uint sgid, uint chunk, uint cps,
                                   uint fr_r, uint col_p, ushort prev1) {
    for (uint part = 0u; part < cps; ++part) {
        if (part == chunk) {
            half2 h[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                // B already includes h0 at t=0. A is zero on episode resets.
                float2 v = B[j];
                if (chunk != 0u && fr_r == 0u)
                    v = fma(A[j], float2(carry[(sgid - 1u) * 16u + j * 4u + col_p]), v);
                h[j] = half2(v);
            }
            #pragma unroll
            for (uint r = 1u; r < 8u; ++r) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const half2 prev = simd_shuffle(h[j], prev1);
                    if (fr_r == r) h[j] = half2(fma(A[j], float2(prev), B[j]));
                }
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                B[j] = float2(h[j]);
                if (fr_r == 7u && part + 1u < cps)
                    carry[sgid * 16u + j * 4u + col_p] = h[j];
            }
        }
        if (part + 1u < cps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// M4-Optimized Parallel-Affine MinGRU Training Forward (--fused-scan):
//   - Cuts threadgroup SRAM from 28,160 B -> 13,568 B (unlocking 2 threadgroups/core on Apple M4)
//   - Evaluates all 64 rows' gates (z, h_tilde, g) across ALL 256 threads (8/8 simdgroups) in parallel instead of
//     stalling 7 of 8 simdgroups on a 32-step serial loop
//   - Uses a 3-round affine scan unless RMSNorm requires the same per-step rounding as rollout
//   - Stores post-activation (z, h_tilde, g) in proj_off[l] so backward eliminates 100% of sigmoid/tanh transcendentals
// ============================================================================
kernel void mingru_fast_train_fwd_h32_f16(
    device half*                  act         [[buffer(0)]],
    device const half*            weights_f16 [[buffer(1)]],
    device const float*           weights_f32 [[buffer(2)]],
    device const float*           dones       [[buffer(3)]],
    constant FusedTrainFwdParams& fp          [[buffer(4)]],
    device const half*            obs_src     [[buffer(5)]],
    device const uint*            perm        [[buffer(6)]],
    device float*                 values      [[buffer(7)]],
    device const float*           rewards     [[buffer(8)]],
    device float*                 adv_out     [[buffer(9)]],
    device float*                 ret_out     [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint MB  = fp.MB, T = fp.T;
    const uint cps = T >> 3;
    const uint spt = 64u / T;
    const uint b0  = tgid * spt;
    if (b0 >= MB) return;

    const uint fq    = lane >> 2;
    const uint fr_r  = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c  = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint col_p = fr_c >> 1;
    const uint row   = sgid * 8u + fr_r;
    const uint seq   = sgid / cps;
    const uint chunk = sgid % cps;
    const uint t     = chunk * 8u + fr_r;
    const uint b     = b0 + seq;
    const bool live  = b < MB;
    const size_t gr  = (size_t)t * MB + b;
    const size_t tr  = (size_t)tgid * 64u + row;  // tile-contiguous row: seq * T + t inside tile `tgid`

    const ushort prev1 = fz_lane_of((fr_r >= 1u) ? (fr_r - 1u) : 0u, col_p);
    const ushort prev2 = fz_lane_of((fr_r >= 2u) ? (fr_r - 2u) : 0u, col_p);
    const ushort prev4 = fz_lane_of((fr_r >= 4u) ? (fr_r - 4u) : 0u, col_p);

    // 13,568 B (13.25 KB -> 2 threadgroups/core on M4): sX[64][36] half + sW[96][36] half + sMap[8][16] float4
    threadgroup float4  sBuf4[848];
    threadgroup half*   sX   = (threadgroup half*)sBuf4;
    threadgroup half*   sW   = (threadgroup half*)(sBuf4 + 288);
    threadgroup half*   sWe  = sW + 64u * 36u;
    threadgroup float4* sMap = sBuf4 + 720;

    simdgroup_float8x8 acc[12];
    const bool tile_internal = fp.store_gates != 0u;

    // 1. Encoder (+ optional --fused-gather) with double-wide k0 += 64 staging (0 extra SRAM, 8 -> 4 barriers!)
    {
        threadgroup half* sEObs = sX;
        threadgroup half* sEWe  = sX + 64u * 68u;
        for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device half*       obs   = act + fp.obs_off;
        device const half* W_enc = weights_f16 + fp.w_enc_off;
        const uint K = fp.K;
        const bool gather = fp.gather != 0u;
        size_t at[4], from[4];
        bool   in_mb[4];
        for (uint i = 0u; i < 4u; ++i) {
            const uint r  = (lid >> 4) + i * 16u;
            const uint rb = b0 + r / T;
            in_mb[i] = rb < MB;
            at[i]    = ((size_t)(r % T) * MB + rb) * K;
            from[i]  = (gather && in_mb[i]) ? ((size_t)(r % T) * fp.src_envs + perm[rb]) * K : 0u;
        }
        const uint c4 = (lid & 15u) * 4u;
        for (uint k0 = 0u; k0 < K; k0 += 64u) {
            const uint gc = k0 + c4;
            half4 v[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                v[i] = half4(0.0h);
                if (in_mb[i] && gc < K) {
                    v[i] = gather ? *(device const half4*)(obs_src + from[i] + gc) : *(device const half4*)(obs + at[i] + gc);
                }
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                if (gather && fp.skip_obs_write == 0u && in_mb[i] && gc < K) *(device half4*)(obs + at[i] + gc) = v[i];
                *(threadgroup half4*)(sEObs + ((lid >> 4) + i * 16u) * 68u + c4) = v[i];
            }
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const uint r = (lid >> 4) + i * 16u;
                *(threadgroup half4*)(sEWe + r * 68u + c4) =
                    (gc < K) ? *(device const half4*)(W_enc + (size_t)r * K + gc) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_end = min(64u, K - k0);
            for (uint kk = 0u; kk < k_end; kk += 8u) {
                simdgroup_half8x8 af, bf[4];
                simdgroup_load(af, sEObs + (sgid * 8u) * 68u + kk, 68u);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sEWe + (j * 8u) * 68u + kk, 68u, 0, true);
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[j], af, bf[j], acc[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device const float* b_enc = weights_f32 + fp.b_enc_off;
        device half* enc_u = act + fp.enc_u_off;
        device half* x0    = act + fp.x_off[0];
        const size_t x0_r  = tile_internal ? tr : gr;
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c   = j * 8u + fr_c;
            const float2 raw = reinterpret_cast<thread float2&>(acc[j].thread_elements());
            const float2 u   = raw + float2(b_enc[c], b_enc[c + 1u]);
            const half2  x   = half2(u * fz_sigmoid2(u));
            *(threadgroup half2*)(sX + row * 36u + c) = x;
            if (live) *(device half2*)(enc_u + gr * 32u + c) = half2(raw);
            if (tile_internal || live) *(device half2*)(x0 + x0_r * 32u + c) = live ? x : half2(0.0h);
        }
    }

    // 2. MinGRU + highway layers with 256-thread parallel gate evaluation + 4x-ILP affine scan.
    const bool is_done = live && (dones[gr] != 0.0f);
    for (uint l = 0u; l < fp.num_layers; ++l) {
        for (uint j = 0u; j < 12u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const half* W_blk = weights_f16 + fp.w_blk_off[l];
        for (uint idx = lid; idx < 768u; idx += 256u) {
            *(threadgroup half4*)(sW + (idx >> 3) * 36u + (idx & 7u) * 4u) =
                *(device const half4*)(W_blk + (size_t)(idx >> 3) * 32u + (idx & 7u) * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 af;
            simdgroup_load(af, sX + (sgid * 8u) * 36u + kk, 36u);
            for (uint j = 0u; j < 12u; ++j) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, sW + (j * 8u) * 36u + kk, 36u, 0, true);
                simdgroup_multiply_accumulate(acc[j], af, bf, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* b_blk = weights_f32 + fp.b_blk_off[l];
        device half*        proj  = act + fp.proj_off[l];
        device const half*  h0_l  = act + fp.h0_off[l];
        const size_t        ir    = tile_internal ? tr : gr;
        float2 A[4], B[4], g[4];

        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c       = j * 8u + fr_c;
            const half2  pz      = half2(reinterpret_cast<thread float2&>(acc[j].thread_elements()));
            const half2  ph      = half2(reinterpret_cast<thread float2&>(acc[4u + j].thread_elements()));
            const half2  pg      = half2(reinterpret_cast<thread float2&>(acc[8u + j].thread_elements()));
            const float2 z       = fz_sigmoid2(float2(pz) + float2(b_blk[c], b_blk[c + 1u]));
            const float2 h_tilde = mp_gru_tanh(float2(ph) + float2(b_blk[32u + c], b_blk[33u + c]));
            const float2 gv      = fz_sigmoid2(float2(pg) + float2(b_blk[64u + c], b_blk[65u + c]));
            g[j] = gv;
            if (tile_internal || live) {
                *(device half2*)(proj + ir * 96u + c)       = tile_internal ? half2(z)       : pz;
                *(device half2*)(proj + ir * 96u + 32u + c) = tile_internal ? half2(h_tilde) : ph;
                *(device half2*)(proj + ir * 96u + 64u + c) = tile_internal ? half2(gv)      : pg;
            }
            if (t == 0u) {
                const float2 h_init = (live && !is_done) ? float2(*(device const half2*)(h0_l + (size_t)b * 32u + c))
                                                         : float2(0.0f);
                A[j] = float2(0.0f);
                B[j] = fp.rms_norm != 0u ? fma(1.0f - z, h_init, z * h_tilde)
                                         : (1.0f - z) * h_init + z * h_tilde;
            } else {
                A[j] = is_done ? float2(0.0f) : (1.0f - z);
                B[j] = z * h_tilde;
            }
        }

        if (fp.rms_norm != 0u) {
            fz_rmsnorm_scan(A, B, (threadgroup half2*)sMap, sgid, chunk, cps, fr_r, col_p, prev1);
        } else {
            // Hillis-Steele composition across the eight steps of this SIMD group.
            float2 ap[4], bp[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { ap[j] = simd_shuffle(A[j], prev1); bp[j] = simd_shuffle(B[j], prev1); }
            if (fr_r >= 1u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bp[j] + B[j]; A[j] = A[j] * ap[j]; }
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { ap[j] = simd_shuffle(A[j], prev2); bp[j] = simd_shuffle(B[j], prev2); }
            if (fr_r >= 2u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bp[j] + B[j]; A[j] = A[j] * ap[j]; }
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { ap[j] = simd_shuffle(A[j], prev4); bp[j] = simd_shuffle(B[j], prev4); }
            if (fr_r >= 4u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bp[j] + B[j]; A[j] = A[j] * ap[j]; }
            }
            if (cps > 1u) {
                if (fr_r == 7u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) sMap[sgid * 16u + j * 4u + col_p] = float4(A[j], B[j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        device half* mg    = act + fp.mg_off[l];
        device half* x_out = act + fp.x_off[l + 1u];
        const bool   last  = (l + 1u == fp.num_layers);
        const bool   tile_xo = (!last && tile_internal) || (last && fp.tile_top_x != 0u);
        const size_t xo_r  = tile_xo ? tr : gr;
        if (fp.rms_norm != 0u) {
            float2 u_rms[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                const half2  h_q   = half2(B[j]);
                const float2 g_q   = float2(half2(g[j]));
                const float2 x_old = float2(*(threadgroup half2*)(sX + row * 36u + c));
                u_rms[j] = g_q * float2(h_q) + (1.0f - g_q) * x_old;
                if (tile_internal || live) *(device half2*)(mg + ir * 32u + c) = live ? h_q : half2(0.0h);
            }
            const float inv_rms = fz_rmsnorm_inv_rms(u_rms);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint  c     = j * 8u + fr_c;
                const half2 x_new = half2(u_rms[j] * inv_rms);
                *(threadgroup half2*)(sX + row * 36u + c) = x_new;
                if (tile_xo || live) *(device half2*)(x_out + xo_r * 32u + c) = live ? x_new : half2(0.0h);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                float2 h = B[j];
                if (chunk > 0u) {
                    float2 h_carry = sMap[(seq * cps + 0u) * 16u + j * 4u + col_p].zw;
                    for (uint pc = 1u; pc < chunk; ++pc) {
                        const float4 m = sMap[(seq * cps + pc) * 16u + j * 4u + col_p];
                        h_carry = m.xy * h_carry + m.zw;
                    }
                    h = A[j] * h_carry + B[j];
                }
                const float2 x_old = float2(*(threadgroup half2*)(sX + row * 36u + c));
                const half2  x_new = half2(g[j] * h + (1.0f - g[j]) * x_old);
                *(threadgroup half2*)(sX + row * 36u + c) = x_new;
                if (tile_internal || live) *(device half2*)(mg + ir * 32u + c) = live ? half2(h) : half2(0.0h);
                if (tile_xo || live) *(device half2*)(x_out + xo_r * 32u + c) = live ? x_new : half2(0.0h);
            }
        }
    }

    if (fp.do_critic != 0u) {
        device const half*  W_crt = weights_f16 + fp.w_crt_off;
        device const float* b_crt = weights_f32 + fp.b_crt_off;
        float v_out = 0.0f;
        if (fp.hl_gauss != 0u) {
            v_out = fz_hl_gauss_eval_sX(sX, W_crt, b_crt, sgid, fr_c);
        } else {
            float v = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                v += dot(float2(*(threadgroup half2*)(sX + row * 36u + c)), float2(*(device const half2*)(W_crt + c)));
            }
            v += simd_shuffle_xor(v, 1u);
            v += simd_shuffle_xor(v, 8u);
            v_out = v + b_crt[0];
        }
        if (fr_c == 0u) {
            if (live) values[gr] = v_out;
            if (fp.do_gae != 0u) ((threadgroup float*)sW)[row] = v_out;
        }
        if (fp.do_gae != 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid < spt) {
                const uint mb = b0 + lid;
                if (mb < MB) {
                    threadgroup const float* sVal = (threadgroup const float*)sW + lid * T;
                    const uint src_b = (fp.gae_contiguous != 0u) ? mb : perm[mb];
                    const uint last  = (T - 1u) * MB + mb;
                    adv_out[last] = 0.0f;
                    ret_out[last] = sVal[T - 1u];
                    float gae = 0.0f;
                    for (int ti = (int)T - 2; ti >= 0; --ti) {
                        const uint  ut           = (uint)ti;
                        const uint  idx          = ut * MB + mb;
                        const uint  src          = ut * fp.src_envs + src_b;
                        const float rw           = (fp.clamp_rewards != 0u) ? clamp(rewards[src], -1.0f, 1.0f) : rewards[src];
                        const float next_nonterm = 1.0f - dones[idx + MB];
                        const float val          = sVal[ut];
                        const float delta        = rw + fp.gamma * sVal[ut + 1u] * next_nonterm - val;
                        gae          = delta + fp.gamma * fp.gae_lambda * next_nonterm * gae;
                        adv_out[idx] = gae;
                        ret_out[idx] = gae + val;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Single-Pass Fused Gather + 4-Layer MinGRU Forward + Critic + Inline SRAM GAE + Actor Heads + PPO Loss + Head dW/dX!
//   - 14,784 B SRAM (<= 16,384 B -> full 2 TGs/core on Apple M4!)
//   - Persistent TG loop over tiles [t_start, t_end) accumulates head dW/db/metrics in SRAM (<= 80 partials total!)
//   - Eliminates t_obs writeback, pso_g_scal, pso_g_h0, t_layer_in[L], t_values, mb_adv, mb_ret, AND heads_loss_bwd!
// ============================================================================
kernel void mingru_flash_fwd_heads_h32_f16(
    device half*                  act          [[buffer(0)]],
    device const half*            weights_f16  [[buffer(1)]],
    device const float*           weights_f32  [[buffer(2)]],
    device const float*           dones_src    [[buffer(3)]],
    constant FusedTrainFwdParams& fp           [[buffer(4)]],
    device const half*            obs_src      [[buffer(5)]],
    device const uint*            perm         [[buffer(6)]],
    device const float*           rewards      [[buffer(7)]],
    device const half*            h0_src       [[buffer(8)]],
    device const void*            actions_src  [[buffer(9)]],
    device const float*           old_lp_src   [[buffer(10)]],
    device const float*           old_v_src    [[buffer(11)]],
    device const uint8_t*         masks_src    [[buffer(12)]],
    device float*                 dw_part      [[buffer(13)]],
    constant PpoLossParams&       pp           [[buffer(14)]],
    device const float*           adv_src      [[buffer(15)]],
    device const float*           ret_src      [[buffer(16)]],
    device const PpoMetricsBuf*   metrics      [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint MB          = fp.MB, T = fp.T, G = fp.heads_groups;
    const uint cps         = T >> 3;
    const uint spt         = 64u / T;
    const uint total_tiles = (MB + spt - 1u) / spt;
    if (tgid >= G) return;

    const uint t_start = (tgid * total_tiles) / G;
    const uint t_end   = ((tgid + 1u) * total_tiles) / G;

    const uint fq    = lane >> 2;
    const uint fr_r  = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c  = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint col_p = fr_c >> 1;
    const uint row   = sgid * 8u + fr_r;
    const uint seq   = sgid / cps;
    const uint chunk = sgid % cps;
    const uint t     = chunk * 8u + fr_r;

    const ushort prev1 = fz_lane_of((fr_r >= 1u) ? (fr_r - 1u) : 0u, col_p);
    const ushort prev2 = fz_lane_of((fr_r >= 2u) ? (fr_r - 2u) : 0u, col_p);
    const ushort prev4 = fz_lane_of((fr_r >= 4u) ? (fr_r - 4u) : 0u, col_p);

    const uint   sample_r  = lid >> 2;
    const uint   sub       = lid & 3u;
    const ushort head_lane = (ushort)(lane & ~3u);
    const uint   O         = pp.actor_out_dim;

    // 14,624 B SRAM (<= 16,384 B -> full 2 TGs/core on Apple M4!):
    //   sBuf4[848] = 13,568 B (sX + sW + sMap; after layer L-1, sW+sMap [8,960 B] aliases sVal/sAdv/sRet + per-sg dWa!)
    //   sWa[8][8]  =  1,024 B (pinned Actor weights)
    //   s_ba[8]    =     32 B (pinned Actor biases)
    threadgroup float4  sBuf4[848];
    threadgroup float4  sWa[8][8];
    threadgroup float   s_ba[8];

    threadgroup half*   sX   = (threadgroup half*)sBuf4;
    threadgroup half*   sW   = (threadgroup half*)(sBuf4 + 288);
    threadgroup float4* sMap = sBuf4 + 720;

    device const half*  W_act = weights_f16 + fp.w_act_off;
    device const float* b_act = weights_f32 + fp.b_act_off;
    device const half*  W_crt = weights_f16 + fp.w_crt_off;
    device const float* b_crt = weights_f32 + fp.b_crt_off;
    device half*        d_cur = act + fp.d_cur_off;

    if (lid < 64u) {
        const uint a  = lid >> 3;
        const uint c4 = lid & 7u;
        sWa[a][c4] = (a < O) ? float4(*(device const half4*)(W_act + (size_t)a * 32u + c4 * 4u)) : float4(0.0f);
    }
    if (lid < 8u) s_ba[lid] = (lid < O) ? b_act[lid] : 0.0f;

    const float4 wc0 = float4(*(device const half4*)(W_crt + sub * 8u));
    const float4 wc1 = float4(*(device const half4*)(W_crt + sub * 8u + 4u));
    const float  bc0 = b_crt[0];

    // Persistent thread-local accumulators across [t_start, t_end):
    //   lane < 4 in each simdgroup (32 threads total across 8 simdgroups -> 32 * 8 = 256 floats of dW_act,
    //   or each sub owns 8 cols, summed across tiles in 2 float4s per action? Even lower VGPRs: O <= 4 on Breakout ->
    //   for general O <= 8, lane == a (lanes 0..7 of each simdgroup? No: lane = a*4 + sub -> 8 actions * 4 subs = 32 lanes
    //   of ONE simdgroup! All 8*32 = 256 elements of dW_act fit in JUST TWO float4 REGISTERS (dwa_acc0, dwa_acc1) PER THREAD!!)
    const uint my_act = lane >> 2;  // 0..7 -> exact bijection of (my_act, sub) onto [8 actions, 32 cols] in 32 lanes!
    float4 dwa_acc0 = float4(0.0f), dwa_acc1 = float4(0.0f);
    float  dba_acc  = 0.0f;  // accumulated on lane < 8
    float4 dwc0     = float4(0.0f), dwc1 = float4(0.0f);
    float  dbc      = 0.0f;
    float  acc_pg = 0.0f, acc_vf = 0.0f, acc_ent = 0.0f, acc_kl = 0.0f, acc_cf = 0.0f;

    const float adv_mean    = (pp.normalize_adv != 0u) ? metrics->adv_mean : 0.0f;
    const float adv_inv_std = (pp.normalize_adv != 0u) ? metrics->adv_inv_std : 1.0f;
    const bool  perm_in     = fp.perm_dones_h0 != 0u;
    const bool  contig_gae  = fp.gae_contiguous != 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tile = t_start; tile < t_end; ++tile) {
        const uint   b0     = tile * spt;
        const uint   b      = b0 + seq;
        const bool   live   = b < MB;
        const uint   src_b  = live ? (contig_gae ? b : perm[b]) : 0u;
        const size_t gr     = (size_t)t * MB + b;
        const size_t tr     = (size_t)tile * 64u + row;
        const size_t dn_idx = perm_in ? ((size_t)t * fp.src_envs + src_b) : gr;

        simdgroup_float8x8 acc[12];

        // 1. Encoder (+ direct obs gather, zero t_obs writeback when skip_obs_write != 0!)
        {
            threadgroup half* sEObs = sX;
            threadgroup half* sEWe  = sX + 64u * 68u;
            for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device half*       obs   = act + fp.obs_off;
            device const half* W_enc = weights_f16 + fp.w_enc_off;
            const uint K = fp.K;
            const bool gather = fp.gather != 0u;
            size_t at[4], from[4];
            bool   in_mb[4];
            for (uint i = 0u; i < 4u; ++i) {
                const uint r  = (lid >> 4) + i * 16u;
                const uint rb = b0 + r / T;
                in_mb[i] = rb < MB;
                at[i]    = ((size_t)(r % T) * MB + rb) * K;
                from[i]  = (gather && in_mb[i]) ? ((size_t)(r % T) * fp.src_envs + (contig_gae ? rb : perm[rb])) * K : 0u;
            }
            const uint c4 = (lid & 15u) * 4u;
            for (uint k0 = 0u; k0 < K; k0 += 64u) {
                const uint gc = k0 + c4;
                half4 v[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    v[i] = half4(0.0h);
                    if (in_mb[i] && gc < K) {
                        v[i] = gather ? *(device const half4*)(obs_src + from[i] + gc) : *(device const half4*)(obs + at[i] + gc);
                    }
                }
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    if (gather && fp.skip_obs_write == 0u && in_mb[i] && gc < K) *(device half4*)(obs + at[i] + gc) = v[i];
                    *(threadgroup half4*)(sEObs + ((lid >> 4) + i * 16u) * 68u + c4) = v[i];
                }
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    const uint r = (lid >> 4) + i * 16u;
                    *(threadgroup half4*)(sEWe + r * 68u + c4) =
                        (gc < K) ? *(device const half4*)(W_enc + (size_t)r * K + gc) : half4(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint k_end = min(64u, K - k0);
                for (uint kk = 0u; kk < k_end; kk += 8u) {
                    simdgroup_half8x8 af, bf[4];
                    simdgroup_load(af, sEObs + (sgid * 8u) * 68u + kk, 68u);
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sEWe + (j * 8u) * 68u + kk, 68u, 0, true);
                    for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[j], af, bf[j], acc[j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            device const float* b_enc = weights_f32 + fp.b_enc_off;
            device half* enc_u = act + fp.enc_u_off;
            device half* x0    = act + fp.x_off[0];
            for (uint j = 0u; j < 4u; ++j) {
                const uint   c   = j * 8u + fr_c;
                const float2 raw = reinterpret_cast<thread float2&>(acc[j].thread_elements());
                const float2 u   = raw + float2(b_enc[c], b_enc[c + 1u]);
                const half2  x   = half2(u * fz_sigmoid2(u));
                *(threadgroup half2*)(sX + row * 36u + c) = x;
                if (live) *(device half2*)(enc_u + gr * 32u + c) = half2(raw);
                if (fp.num_layers > 0u) *(device half2*)(x0 + tr * 32u + c) = live ? x : half2(0.0h);
            }
        }

        // 2. MinGRU + Highway Layers (x_off[L] is NOT written to DRAM because heads consume sX directly!)
        const bool is_done = live && (dones_src[dn_idx] != 0.0f);
        for (uint l = 0u; l < fp.num_layers; ++l) {
            for (uint j = 0u; j < 12u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            device const half* W_blk = weights_f16 + fp.w_blk_off[l];
            for (uint idx = lid; idx < 768u; idx += 256u) {
                *(threadgroup half4*)(sW + (idx >> 3) * 36u + (idx & 7u) * 4u) =
                    *(device const half4*)(W_blk + (size_t)(idx >> 3) * 32u + (idx & 7u) * 4u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 af;
                simdgroup_load(af, sX + (sgid * 8u) * 36u + kk, 36u);
                for (uint j = 0u; j < 12u; ++j) {
                    simdgroup_half8x8 bf;
                    simdgroup_load(bf, sW + (j * 8u) * 36u + kk, 36u, 0, true);
                    simdgroup_multiply_accumulate(acc[j], af, bf, acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const float* b_blk = weights_f32 + fp.b_blk_off[l];
            device half*        proj  = act + fp.proj_off[l];
            device const half*  h0_l  = perm_in ? (h0_src + (size_t)l * fp.h0_src_stride) : (act + fp.h0_off[l]);
            const size_t        h0_b  = perm_in ? (size_t)src_b : (size_t)b;
            float2 A[4], B[4], g[4];

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint   c       = j * 8u + fr_c;
                const half2  pz      = half2(reinterpret_cast<thread float2&>(acc[j].thread_elements()));
                const half2  ph      = half2(reinterpret_cast<thread float2&>(acc[4u + j].thread_elements()));
                const half2  pg      = half2(reinterpret_cast<thread float2&>(acc[8u + j].thread_elements()));
                const float2 z       = fz_sigmoid2(float2(pz) + float2(b_blk[c], b_blk[c + 1u]));
                const float2 h_tilde = mp_gru_tanh(float2(ph) + float2(b_blk[32u + c], b_blk[33u + c]));
                const float2 gv      = fz_sigmoid2(float2(pg) + float2(b_blk[64u + c], b_blk[65u + c]));
                g[j] = gv;
                *(device half2*)(proj + tr * 96u + c)       = half2(z);
                *(device half2*)(proj + tr * 96u + 32u + c) = half2(h_tilde);
                *(device half2*)(proj + tr * 96u + 64u + c) = half2(gv);
                if (t == 0u) {
                    const float2 h_init = (live && !is_done) ? float2(*(device const half2*)(h0_l + h0_b * 32u + c))
                                                             : float2(0.0f);
                    A[j] = float2(0.0f);
                    B[j] = fp.rms_norm != 0u ? fma(1.0f - z, h_init, z * h_tilde)
                                             : (1.0f - z) * h_init + z * h_tilde;
                } else {
                    A[j] = is_done ? float2(0.0f) : (1.0f - z);
                    B[j] = z * h_tilde;
                }
            }

            if (fp.rms_norm != 0u) {
                fz_rmsnorm_scan(A, B, (threadgroup half2*)sMap, sgid, chunk, cps, fr_r, col_p, prev1);
            } else {
                float2 ap[4], bp[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { ap[j] = simd_shuffle(A[j], prev1); bp[j] = simd_shuffle(B[j], prev1); }
                if (fr_r >= 1u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bp[j] + B[j]; A[j] = A[j] * ap[j]; }
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { ap[j] = simd_shuffle(A[j], prev2); bp[j] = simd_shuffle(B[j], prev2); }
                if (fr_r >= 2u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bp[j] + B[j]; A[j] = A[j] * ap[j]; }
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { ap[j] = simd_shuffle(A[j], prev4); bp[j] = simd_shuffle(B[j], prev4); }
                if (fr_r >= 4u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bp[j] + B[j]; A[j] = A[j] * ap[j]; }
                }
                if (cps > 1u) {
                    if (fr_r == 7u) {
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) sMap[sgid * 16u + j * 4u + col_p] = float4(A[j], B[j]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            device half* mg    = act + fp.mg_off[l];
            device half* x_out = act + fp.x_off[l + 1u];
            const bool   last  = (l + 1u == fp.num_layers);
            if (fp.rms_norm != 0u) {
                float2 u_rms[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint c = j * 8u + fr_c;
                    const half2  h_q   = half2(B[j]);
                    const float2 g_q   = float2(half2(g[j]));
                    const float2 x_old = float2(*(threadgroup half2*)(sX + row * 36u + c));
                    u_rms[j] = g_q * float2(h_q) + (1.0f - g_q) * x_old;
                    *(device half2*)(mg + tr * 32u + c) = live ? h_q : half2(0.0h);
                }
                const float inv_rms = fz_rmsnorm_inv_rms(u_rms);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint  c     = j * 8u + fr_c;
                    const half2 x_new = half2(u_rms[j] * inv_rms);
                    *(threadgroup half2*)(sX + row * 36u + c) = x_new;
                    if (!last) *(device half2*)(x_out + tr * 32u + c) = live ? x_new : half2(0.0h);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint c = j * 8u + fr_c;
                    float2 h = B[j];
                    if (chunk > 0u) {
                        float2 h_carry = sMap[(seq * cps + 0u) * 16u + j * 4u + col_p].zw;
                        for (uint pc = 1u; pc < chunk; ++pc) {
                            const float4 m = sMap[(seq * cps + pc) * 16u + j * 4u + col_p];
                            h_carry = m.xy * h_carry + m.zw;
                        }
                        h = A[j] * h_carry + B[j];
                    }
                    const float2 x_old = float2(*(threadgroup half2*)(sX + row * 36u + c));
                    const half2  x_new = half2(g[j] * h + (1.0f - g[j]) * x_old);
                    *(threadgroup half2*)(sX + row * 36u + c) = x_new;
                    *(device half2*)(mg + tr * 32u + c) = live ? half2(h) : half2(0.0h);
                    if (!last) *(device half2*)(x_out + tr * 32u + c) = live ? x_new : half2(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Inline Critic + SRAM GAE + Actor Heads + PPO Clipped Loss + Head dW/db/dX (ZERO DRAM intermediate I/O!)
        threadgroup float* sTileVal = (threadgroup float*)sW;         // [64] float = 256 B
        threadgroup float* sTileAdv = sTileVal + 64u;                 // [64] float = 256 B
        threadgroup float* sTileRet = sTileVal + 128u;                // [64] float = 256 B

        const uint   h_seq   = sample_r / T;
        const uint   h_t     = sample_r % T;
        const uint   h_b     = b0 + h_seq;
        const bool   h_live  = h_b < MB;
        const uint   h_src_b = h_live ? (contig_gae ? h_b : perm[h_b]) : 0u;
        const size_t h_gr    = (size_t)h_t * MB + h_b;
        const size_t h_src   = perm_in ? ((size_t)h_t * fp.src_envs + h_src_b) : h_gr;
        const size_t h_tr    = (size_t)tile * 64u + sample_r;

        float4 hx0 = float4(0.0f), hx1 = float4(0.0f);
        if (h_live) {
            hx0 = float4(*(threadgroup const half4*)(sX + sample_r * 36u + sub * 8u));
            hx1 = float4(*(threadgroup const half4*)(sX + sample_r * 36u + sub * 8u + 4u));
        }

        float v_dot = dot(hx0, wc0) + dot(hx1, wc1);
        v_dot += simd_shuffle_xor(v_dot, 1u);
        v_dot += simd_shuffle_xor(v_dot, 2u);
        const float val = v_dot + bc0;
        if (sub == 0u) sTileVal[sample_r] = val;

        if (fp.do_gae != 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid < spt) {
                const uint mb = b0 + lid;
                if (mb < MB) {
                    const uint sb    = contig_gae ? mb : perm[mb];
                    const uint base  = lid * T;
                    sTileAdv[base + T - 1u] = 0.0f;
                    sTileRet[base + T - 1u] = sTileVal[base + T - 1u];
                    float gae = 0.0f;
                    for (int ti = (int)T - 2; ti >= 0; --ti) {
                        const uint  ut           = (uint)ti;
                        const size_t r_src       = (size_t)ut * fp.src_envs + sb;
                        const size_t d_next      = perm_in ? ((size_t)(ut + 1u) * fp.src_envs + sb)
                                                           : ((size_t)(ut + 1u) * MB + mb);
                        const float rw           = (fp.clamp_rewards != 0u) ? clamp(rewards[r_src], -1.0f, 1.0f) : rewards[r_src];
                        const float next_nonterm = 1.0f - dones_src[d_next];
                        const float v_cur        = sTileVal[base + ut];
                        const float delta        = rw + fp.gamma * sTileVal[base + ut + 1u] * next_nonterm - v_cur;
                        gae                      = delta + fp.gamma * fp.gae_lambda * next_nonterm * gae;
                        sTileAdv[base + ut]      = gae;
                        sTileRet[base + ut]      = gae + v_cur;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float logits_reg[8];
        for (uint a = 0u; a < O; ++a) {
            float s = dot(hx0, sWa[a][sub * 2u + 0u]) + dot(hx1, sWa[a][sub * 2u + 1u]);
            s += simd_shuffle_xor(s, 1u);
            s += simd_shuffle_xor(s, 2u);
            logits_reg[a] = s + s_ba[a];
        }

        float dl_reg[8];
        for (uint a = 0u; a < O; ++a) dl_reg[a] = 0.0f;
        float dv_f = 0.0f;

        if (h_live && sub == 0u) {
            const float clip_c  = pp.clip_coef;
            const float vf_c    = pp.vf_coef;
            const float ent_c   = pp.ent_coef;
            const float gscale  = pp.grad_scale;
            const float raw_adv = (fp.do_gae != 0u) ? sTileAdv[sample_r] : adv_src[h_src];
            const float raw_ret = (fp.do_gae != 0u) ? sTileRet[sample_r] : ret_src[h_src];
            const float adv     = (raw_adv - adv_mean) * adv_inv_std;
            const uint  K_br    = pp.action_branches;
            device const int32_t* act_i = (device const int32_t*)actions_src + h_src * K_br;

            float   probs[8], logps[8], br_ent[8];
            uint8_t legal_arr[8];
            float   new_lp = 0.0f, ent = 0.0f;
            uint    off = 0u;
            for (uint br = 0u; br < K_br; ++br) {
                const uint bs = pp.branch_sizes[br];
                bool any_legal = false;
                if (pp.use_action_mask != 0u) {
                    for (uint a = 0u; a < bs; ++a) {
                        if (masks_src[h_src * O + off + a] != 0u) { any_legal = true; break; }
                    }
                }
                const bool apply_mask = (pp.use_action_mask != 0u) && any_legal;
                float max_l = -1e30f;
                for (uint a = 0u; a < bs; ++a) {
                    const uint8_t lg = (!apply_mask || masks_src[h_src * O + off + a] != 0u) ? 1u : 0u;
                    legal_arr[off + a] = lg;
                    if (lg != 0u && logits_reg[off + a] > max_l) max_l = logits_reg[off + a];
                }
                float sum_e = 0.0f;
                for (uint a = 0u; a < bs; ++a) {
                    if (legal_arr[off + a] != 0u) sum_e += exp(logits_reg[off + a] - max_l);
                }
                const float lse = max_l + log(sum_e);
                float eb = 0.0f;
                for (uint a = 0u; a < bs; ++a) {
                    if (legal_arr[off + a] != 0u) {
                        const float lp = logits_reg[off + a] - lse;
                        const float pr = exp(lp);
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
                off += bs;
            }

            const float log_ratio     = new_lp - old_lp_src[h_src];
            const float ratio         = exp(clamp(log_ratio, -20.0f, 20.0f));
            const float approx_kl     = (ratio - 1.0f) - log_ratio;
            const float clipfrac      = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;
            const float pg1           = -adv * ratio;
            const bool  pg_is_clipped = fabs(ratio - 1.0f) > clip_c;
            const float pg2           = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
            const float pg_loss       = (pg_is_clipped && pg2 > pg1) ? pg2 : pg1;
            const float g_logp        = (pg_is_clipped && pg2 > pg1) ? 0.0f : (-adv * ratio);

            off = 0u;
            for (uint br = 0u; br < K_br; ++br) {
                const uint  bs     = pp.branch_sizes[br];
                const uint  chosen = (uint)act_i[br];
                const float eb     = br_ent[br];
                for (uint a = 0u; a < bs; ++a) {
                    if (legal_arr[off + a] != 0u) {
                        const float ind = (a == chosen) ? 1.0f : 0.0f;
                        const float dl  = g_logp * (ind - probs[off + a]) + ent_c * probs[off + a] * (logps[off + a] + eb);
                        dl_reg[off + a] = float(half(clamp(dl * gscale, -1024.0f, 1024.0f)));
                    }
                }
                off += bs;
            }

            const float old_v            = (pp.use_symlog != 0u) ? fz_symlog(old_v_src[h_src]) : old_v_src[h_src];
            const float ret              = (pp.use_symlog != 0u) ? fz_symlog(raw_ret)          : raw_ret;
            const float v_diff           = val - ret;
            const float v_loss_unclipped = v_diff * v_diff;
            const float v_clip_c         = (pp.vf_clip_coef > 0.0f) ? pp.vf_clip_coef : clip_c;
            const bool  v_is_clipped     = fabs(val - old_v) > v_clip_c;
            const float v_clipped        = old_v + clamp(val - old_v, -v_clip_c, v_clip_c);
            const float v_diff_clipped   = v_clipped - ret;
            const float v_loss_clipped   = v_diff_clipped * v_diff_clipped;
            const float vf_loss = 0.5f * ((v_is_clipped && v_loss_clipped > v_loss_unclipped) ? v_loss_clipped : v_loss_unclipped);
            const float dv_raw  = (v_is_clipped && v_loss_clipped > v_loss_unclipped) ? 0.0f : (vf_c * v_diff);
            dv_f = float(half(clamp(dv_raw * gscale, -1024.0f, 1024.0f)));

            acc_pg  += pg_loss;
            acc_vf  += vf_loss;
            acc_ent += ent;
            acc_kl  += approx_kl;
            acc_cf  += clipfrac;
            dbc     += dv_f;
        }

        dv_f = simd_shuffle(dv_f, head_lane);
        dwc0 += dv_f * hx0;
        dwc1 += dv_f * hx1;
        float4 dx0 = dv_f * wc0;
        float4 dx1 = dv_f * wc1;

        for (uint a = 0u; a < O; ++a) {
            const float dla = simd_shuffle(dl_reg[a], head_lane);
            dx0 += dla * sWa[a][sub * 2u + 0u];
            dx1 += dla * sWa[a][sub * 2u + 1u];
            float4 p0 = dla * hx0;
            float4 p1 = dla * hx1;
            p0 += simd_shuffle_xor(p0, 4u);  p1 += simd_shuffle_xor(p1, 4u);
            p0 += simd_shuffle_xor(p0, 8u);  p1 += simd_shuffle_xor(p1, 8u);
            p0 += simd_shuffle_xor(p0, 16u); p1 += simd_shuffle_xor(p1, 16u);
            if (my_act == a) {
                dwa_acc0 += p0;
                dwa_acc1 += p1;
            }
            const float dba_sg = simd_sum((sub == 0u) ? dla : 0.0f);
            if (lane == a) dba_acc += dba_sg;
        }

        if (fp.num_layers == 0u && h_live) {
            device const half*  enc_u = act + fp.enc_u_off;
            device const float* b_enc = weights_f32 + fp.b_enc_off;
            const float4 u0 = float4(*(device const half4*)(enc_u + h_gr * 32u + sub * 8u)) + *(device const float4*)(b_enc + sub * 8u);
            const float4 u1 = float4(*(device const half4*)(enc_u + h_gr * 32u + sub * 8u + 4u)) + *(device const float4*)(b_enc + sub * 8u + 4u);
            const float4 s0 = 1.0f / (1.0f + exp(-u0));
            const float4 s1 = 1.0f / (1.0f + exp(-u1));
            dx0 = dx0 * s0 * (1.0f + u0 * (1.0f - s0));
            dx1 = dx1 * s1 * (1.0f + u1 * (1.0f - s1));
        }

        const size_t dyr = (fp.num_layers > 0u) ? h_tr : h_gr;
        if (fp.num_layers > 0u || h_live) {
            *(device half4*)(d_cur + dyr * 32u + sub * 8u)      = h_live ? half4(dx0) : half4(0.0h);
            *(device half4*)(d_cur + dyr * 32u + sub * 8u + 4u) = h_live ? half4(dx1) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce persistent head accumulators across the 8 simdgroups inside dead sBuf4 SRAM (848 float4s = 13,568 B free!)
    threadgroup float4* s_dWa_sg = sBuf4;                           // [8 sg][8 act * 8 float4] = 512 float4 = 8,192 B
    threadgroup float*  s_misc   = (threadgroup float*)(sBuf4 + 512);  // [8 sg * 48] = 384 floats = 96 float4 (608 <= 848!)

    s_dWa_sg[sgid * 64u + my_act * 8u + sub * 2u + 0u] = dwa_acc0;
    s_dWa_sg[sgid * 64u + my_act * 8u + sub * 2u + 1u] = dwa_acc1;

    dwc0 += simd_shuffle_xor(dwc0, 4u);  dwc1 += simd_shuffle_xor(dwc1, 4u);
    dwc0 += simd_shuffle_xor(dwc0, 8u);  dwc1 += simd_shuffle_xor(dwc1, 8u);
    dwc0 += simd_shuffle_xor(dwc0, 16u); dwc1 += simd_shuffle_xor(dwc1, 16u);
    if (lane < 4u) {
        *(threadgroup float4*)(s_misc + sgid * 48u + sub * 8u)      = dwc0;
        *(threadgroup float4*)(s_misc + sgid * 48u + sub * 8u + 4u) = dwc1;
    }
    if (lane < 8u) {
        s_misc[sgid * 48u + 32u + lane] = dba_acc;
    }
    const float sg_pg  = simd_sum(acc_pg);
    const float sg_vf  = simd_sum(acc_vf);
    const float sg_ent = simd_sum(acc_ent);
    const float sg_kl  = simd_sum(acc_kl);
    const float sg_cf  = simd_sum(acc_cf);
    const float sg_dbc = simd_sum(dbc);
    if (lane == 0u) {
        s_misc[sgid * 48u + 40u] = sg_dbc;
        s_misc[sgid * 48u + 41u] = sg_pg;
        s_misc[sgid * 48u + 42u] = sg_vf;
        s_misc[sgid * 48u + 43u] = sg_ent;
        s_misc[sgid * 48u + 44u] = sg_kl;
        s_misc[sgid * 48u + 45u] = sg_cf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = dw_part + (size_t)tgid * 320u;
    threadgroup const float* dwa_f = (threadgroup const float*)s_dWa_sg;
    if (lid < O * 32u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < 8u; ++sg) sum += dwa_f[sg * 256u + lid];
        dst[lid] = sum;
    }
    if (lid < O) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < 8u; ++sg) sum += s_misc[sg * 48u + 32u + lid];
        dst[256u + lid] = sum;
    }
    if (lid < 32u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < 8u; ++sg) sum += s_misc[sg * 48u + lid];
        dst[264u + lid] = sum;
    }
    if (lid < 6u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < 8u; ++sg) sum += s_misc[sg * 48u + 40u + lid];
        dst[296u + lid] = sum;
    }
}

// ============================================================================
// M4-Optimized Low-VGPR 15.3 KB-SRAM (2 TGs/core!) Transcendental-Free MinGRU Layer Backward (--fused-scan):
//   - Tile-contiguous [tiles, 64, C] reads/writes for x_in, mg, proj=(z, h_tilde, g) and inter-layer dy:
//     32x TLB/cache-line locality (t and t-1 sit 64 bytes apart in the same cache line instead of 128 KB apart!)
//   - Reads x_in directly via simdgroup_load(device*) from contiguous L1 cache (0 bytes sX SRAM!) and W_blk from
//     6 KB L1-resident device cache (0 bytes sW SRAM!) -> total SRAM = 15,360 B <= 16 KB (2 TGs/core on M4!)
//   - Only acc_w[6] (12 floats) persistent registers instead of acc_w[4][6] (48 floats) -> doubles occupancy!
//   - ZERO sigmoid, ZERO tanh, ZERO exp, ZERO divides, ZERO b_blk loads in the MinGRU layer!
// ============================================================================
kernel void mingru_fast_train_bwd_layer_h32_f16(
    device half*                      act         [[buffer(0)]],
    device const half*                weights_f16 [[buffer(1)]],
    device const float*               weights_f32 [[buffer(2)]],
    device const float*               dones       [[buffer(3)]],
    constant FusedTrainBwdFastParams& fp          [[buffer(4)]],
    device float*                     d_h0        [[buffer(5)]],
    device float*                     dw_part     [[buffer(6)]],
    device float*                     db_part     [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint MB = fp.MB, T = fp.T, G = fp.groups;
    if (tgid >= G) return;
    const uint cps = T >> 3;
    const uint spt = 64u / T;

    const uint fq    = lane >> 2;
    const uint fr_r  = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c  = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint col_p = fr_c >> 1;
    const uint row   = sgid * 8u + fr_r;
    const uint seq   = sgid / cps;
    const uint chunk = sgid % cps;
    const uint t     = chunk * 8u + fr_r;
    const uint nb    = sgid & 3u;
    const uint mh    = (sgid >> 2) * 6u;
    const ushort opaque_zero = (ushort)(fp.T >> 30);

    const ushort from1 = fz_lane_of(min(fr_r + 1u, 7u), col_p);
    const ushort from2 = fz_lane_of(min(fr_r + 2u, 7u), col_p);
    const ushort from4 = fz_lane_of(min(fr_r + 4u, 7u), col_p);

    // 15,872 B (15.5 KB <= 16 KB -> 2 TGs/core on M4!): sDP[64][100] half (stride 100 eliminates 8-way transpose bank
    // conflicts!) + sAux (3,072 B: sMap / sBiasSg)
    threadgroup float4  sBuf4[992];
    threadgroup half*   sDP     = (threadgroup half*)sBuf4;
    threadgroup float4* sMap    = sBuf4 + 800;
    threadgroup float*  sBiasSg = (threadgroup float*)(sBuf4 + 800);

    device const half*  dy_in   = act + fp.dy_off;
    device const half*  x_in    = act + fp.x_off;
    device const half*  mg      = act + fp.mg_off;
    device const half*  proj    = act + fp.proj_off;
    device const half*  h0      = act + fp.h0_off;
    device const half*  enc_u   = act + fp.enc_u_off;
    device half*        out     = act + fp.out_off;
    device const half*  W_blk   = weights_f16 + fp.w_blk_off;
    device const float* b_enc   = weights_f32 + fp.b_enc_off;
    const bool dy_tm            = fp.dy_time_major != 0u;
    const bool to_enc           = fp.to_encoder != 0u;

    simdgroup_float8x8 acc_w[6];
    for (uint i = 0u; i < 6u; ++i) acc_w[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float b_acc = 0.0f;  // lid < 96 accumulates its column's bias gradient across all tiles (1 scalar VGPR!)

    for (uint tile = tgid * fp.tiles_per_group; tile < (tgid + 1u) * fp.tiles_per_group; ++tile) {
        const uint b0 = tile * spt;
        if (b0 >= MB) break;
        const uint   b         = b0 + seq;
        const bool   live      = b < MB;
        const size_t gr        = (size_t)t * MB + b;
        const size_t tile_base = (size_t)tile * 64u;
        const size_t tr        = tile_base + row;
        const float  keep      = (live && dones[gr] != 0.0f) ? 0.0f : 1.0f;

        float2 dy_loc[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            dy_loc[j] = live ? float2(*(device const half2*)(dy_in + (dy_tm ? gr : tr) * 32u + c)) : float2(0.0f);
        }
        if (fp.rms_norm != 0u) {
            float2 u_rms[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                if (live) {
                    const float2 x_t  = float2(*(device const half2*)(x_in + tr * 32u + c));
                    const float2 fx_t = float2(*(device const half2*)(mg + tr * 32u + c));
                    const float2 g_t  = float2(*(device const half2*)(proj + tr * 96u + 64u + c));
                    u_rms[j] = g_t * fx_t + (1.0f - g_t) * x_t;
                } else {
                    u_rms[j] = float2(0.0f);
                }
            }
            fz_rmsnorm_bwd_inplace(dy_loc, u_rms);
        }

        float2  dfx[4], dg_l[4], kz[4], kh[4], A[4], B[4];
        ushort2 skip_bits[4];

        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            const float2 dy_t = dy_loc[j];
            float2 x_t = float2(0.0f), fx_t = float2(0.0f), h_prev = float2(0.0f);
            float2 z = float2(0.0f), h_tilde = float2(0.0f), g = float2(0.0f);
            if (live) {
                x_t    = float2(*(device const half2*)(x_in + tr * 32u + c));
                fx_t   = float2(*(device const half2*)(mg + tr * 32u + c));
                h_prev = (t == 0u) ? float2(*(device const half2*)(h0 + (size_t)b * 32u + c))
                                   : float2(*(device const half2*)(mg + (tr - 1u) * 32u + c));
                z       = float2(*(device const half2*)(proj + tr * 96u + c));
                h_tilde = float2(*(device const half2*)(proj + tr * 96u + 32u + c));
                g       = float2(*(device const half2*)(proj + tr * 96u + 64u + c));
            }
            dfx[j]            = dy_t * g;
            skip_bits[j]      = as_type<ushort2>(half2(dy_t * (1.0f - g))) ^ ushort2(opaque_zero);
            const float2 dgl  = dy_t * (fx_t - x_t) * g * (1.0f - g);
            dg_l[j]           = dgl;
            const float2 h_in = h_prev * keep;
            A[j]              = (1.0f - z) * keep;
            B[j]              = A[j] * dfx[j];
            kz[j]             = (h_tilde - h_in) * z * (1.0f - z);
            kh[j]             = z * (1.0f - h_tilde * h_tilde);
            *(threadgroup half2*)(sDP + row * 100u + 64u + c) = half2(dgl);
        }

        // 4x-ILP interleaved backward Hillis-Steele scan across the 8 steps of this chunk.
        {
            float2 af[4], bf[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from1); bf[j] = simd_shuffle(B[j], from1); }
            if (fr_r + 1u < 8u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf[j] + B[j]; A[j] = A[j] * af[j]; }
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from2); bf[j] = simd_shuffle(B[j], from2); }
            if (fr_r + 2u < 8u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf[j] + B[j]; A[j] = A[j] * af[j]; }
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from4); bf[j] = simd_shuffle(B[j], from4); }
            if (fr_r + 4u < 8u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf[j] + B[j]; A[j] = A[j] * af[j]; }
            }
        }

        float2 carry_gain[4], base[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float2 A_next = simd_shuffle(A[j], from1);
            const float2 B_next = simd_shuffle(B[j], from1);
            carry_gain[j] = (fr_r < 7u) ? A_next : float2(1.0f);
            base[j]       = dfx[j] + ((fr_r < 7u) ? B_next : float2(0.0f));
            if (fr_r == 0u) sMap[sgid * 16u + j * 4u + col_p] = float4(A[j], B[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 b_dz[4], b_dh[4], b_dg[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            float2 carry = float2(0.0f);
            for (uint later = cps - 1u; later > chunk; --later) {
                const float4 m = sMap[(seq * cps + later) * 16u + j * 4u + col_p];
                carry = m.xy * carry + m.zw;
            }
            const float2 dh  = base[j] + carry_gain[j] * carry;
            float2       dzl = dh * kz[j];
            float2       dhr = dh * kh[j];
            float2       dgl = dg_l[j];
            *(threadgroup half2*)(sDP + row * 100u + c)       = half2(dzl);
            *(threadgroup half2*)(sDP + row * 100u + 32u + c) = half2(dhr);
            if (live && t == 0u) {
                const float4 m = sMap[sgid * 16u + j * 4u + col_p];
                *(device float2*)(d_h0 + (size_t)b * 32u + c) = m.xy * carry + m.zw;
            }
            dzl += simd_shuffle_xor(dzl, 2u); dzl += simd_shuffle_xor(dzl, 4u); dzl += simd_shuffle_xor(dzl, 16u);
            dhr += simd_shuffle_xor(dhr, 2u); dhr += simd_shuffle_xor(dhr, 4u); dhr += simd_shuffle_xor(dhr, 16u);
            dgl += simd_shuffle_xor(dgl, 2u); dgl += simd_shuffle_xor(dgl, 4u); dgl += simd_shuffle_xor(dgl, 16u);
            b_dz[j] = dzl; b_dh[j] = dhr; b_dg[j] = dgl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // all reads of sMap done; sDP ready for MMA

        if (fr_r == 0u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                *(threadgroup float2*)(sBiasSg + sgid * 96u + c)       = b_dz[j];
                *(threadgroup float2*)(sBiasSg + sgid * 96u + 32u + c) = b_dh[j];
                *(threadgroup float2*)(sBiasSg + sgid * 96u + 64u + c) = b_dg[j];
            }
        }

        // dX: sDP[8, 96] @ W_blk[96, 32] (W_blk is 6 KB, L1-resident in device cache!)
        simdgroup_float8x8 acc_x[4];
        for (uint j = 0u; j < 4u; ++j) acc_x[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 96u; kk += 8u) {
            simdgroup_half8x8 af;
            simdgroup_load(af, sDP + (sgid * 8u) * 100u + kk, 100u);
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, W_blk + kk * 32u + j * 8u, 32u);
                simdgroup_multiply_accumulate(acc_x[j], af, bf, acc_x[j]);
            }
        }
        // dW: sDP[64, 96]^T @ x_in_tile[64, 32] (stride 100 eliminates 8-way SRAM transpose bank conflicts!)
        device const half* x_tile = x_in + tile_base * 32u;
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 bf;
            simdgroup_load(bf, x_tile + kk * 32u + nb * 8u, 32u);
            for (uint i = 0u; i < 6u; ++i) {
                simdgroup_half8x8 af;
                simdgroup_load(af, sDP + kk * 100u + (mh + i) * 8u, 100u, 0, true);
                simdgroup_multiply_accumulate(acc_w[i], af, bf, acc_w[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // sBiasSg ready, and sDP reads done

        if (lid < 96u) {
            float s = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < 8u; ++sg) s += sBiasSg[sg * 96u + lid];
            b_acc += s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // sBiasSg reads done before next tile writes sMap

        const size_t out_r = to_enc ? gr : tr;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            float2 v = reinterpret_cast<thread float2&>(acc_x[j].thread_elements()) + float2(as_type<half2>(skip_bits[j]));
            if (to_enc) {
                if (live) {
                    const float2 u = float2(*(device const half2*)(enc_u + gr * 32u + c)) + float2(b_enc[c], b_enc[c + 1u]);
                    const float2 s = fz_sigmoid2(u);
                    v = v * s * (1.0f + u * (1.0f - s));
                    *(device half2*)(out + gr * 32u + c) = half2(v);
                }
            } else {
                *(device half2*)(out + out_r * 32u + c) = live ? half2(v) : half2(0.0h);
            }
        }
    }

    device float* w_part = dw_part + (size_t)tgid * 3072u;
    for (uint i = 0u; i < 6u; ++i) simdgroup_store(acc_w[i], w_part + (mh + i) * 256u + nb * 8u, 32u);
    if (lid < 96u) db_part[(size_t)tgid * 96u + lid] = b_acc;
}

// ============================================================================
// FlashMinGRU Multi-Layer Fused Backward (mingru_flash_bwd_all_h32_f16):
//   - Fuses ALL L MinGRU+Highway backward layers + encoder SiLU' into ONE single persistent kernel launch!
//   - Keeps inter-layer gradient `dy_reg[4]` in each thread's own registers across layers L-1 -> ... -> 0 -> SiLU',
//     eliminating 100% of inter-layer t_d_cur / t_d_prev DRAM reads & writes (48+ MB/iter saved)!
//   - Keeps VGPRs <= ~76 (acc_w[6] SLC-cached across balanced tile slices) and SRAM = 15,872 B <= 16 KB (2 TGs/core!)
//   - Padded stride-100 sDP[64][100] eliminates 8-way SRAM bank conflicts on transposed dW simdgroup_load!
//   - Exact balanced tile partitioning (tgid * tiles) / G .. ((tgid + 1) * tiles) / G eliminates straggler TGs!
// ============================================================================
kernel void mingru_flash_bwd_all_h32_f16(
    device half*                       act         [[buffer(0)]],
    device const half*                 weights_f16 [[buffer(1)]],
    device const float*                weights_f32 [[buffer(2)]],
    device const float*                dones       [[buffer(3)]],
    constant FusedFlashBwdAllParams&   fp          [[buffer(4)]],
    device float*                      d_h0_all    [[buffer(5)]],
    device float*                      dw_part_all [[buffer(6)]],
    device float*                      db_part_all [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint MB = fp.MB, T = fp.T, G = fp.groups, L = fp.num_layers;
    if (tgid >= G || L == 0u) return;
    const uint cps = T >> 3;
    const uint spt = 64u / T;

    const uint fq    = lane >> 2;
    const uint fr_r  = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c  = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint col_p = fr_c >> 1;
    const uint row   = sgid * 8u + fr_r;
    const uint seq   = sgid / cps;
    const uint chunk = sgid % cps;
    const uint t     = chunk * 8u + fr_r;
    const uint nb    = sgid & 3u;
    const uint mh    = (sgid >> 2) * 6u;
    const ushort opaque_zero = (ushort)(fp.T >> 30);

    const ushort from1 = fz_lane_of(min(fr_r + 1u, 7u), col_p);
    const ushort from2 = fz_lane_of(min(fr_r + 2u, 7u), col_p);
    const ushort from4 = fz_lane_of(min(fr_r + 4u, 7u), col_p);

    threadgroup float4  sBuf4[992];
    threadgroup half*   sDP     = (threadgroup half*)sBuf4;
    threadgroup float4* sMap    = sBuf4 + 800;
    threadgroup float*  sBiasSg = (threadgroup float*)(sBuf4 + 800);

    device const half*  dy_in = act + fp.dy_off;
    device const half*  enc_u = act + fp.enc_u_off;
    device half*        out   = act + fp.out_off;
    device const float* b_enc = weights_f32 + fp.b_enc_off;
    const bool          dy_tm = fp.dy_time_major != 0u;

    const uint t_start = (tgid * fp.tiles) / G;
    const uint t_end   = ((tgid + 1u) * fp.tiles) / G;

    float b_acc[8];
    for (uint l = 0u; l < 8u; ++l) b_acc[l] = 0.0f;

    if (t_start >= t_end) {
        for (uint l = 0u; l < L; ++l) {
            device float* w_part = dw_part_all + ((size_t)l * G + tgid) * 3072u;
            for (uint idx = lid; idx < 3072u; idx += 256u) w_part[idx] = 0.0f;
            if (lid < 96u) db_part_all[((size_t)l * G + tgid) * 96u + lid] = 0.0f;
        }
        return;
    }

    for (uint tile = t_start; tile < t_end; ++tile) {
        const uint   b0        = tile * spt;
        const uint   b         = b0 + seq;
        const bool   live      = b < MB;
        const size_t gr        = (size_t)t * MB + b;
        const size_t tile_base = (size_t)tile * 64u;
        const size_t tr        = tile_base + row;
        const float  keep      = (live && dones[gr] != 0.0f) ? 0.0f : 1.0f;

        float2 dy_reg[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            dy_reg[j] = live ? float2(*(device const half2*)(dy_in + (dy_tm ? gr : tr) * 32u + c)) : float2(0.0f);
        }

        for (int li = (int)L - 1; li >= 0; --li) {
            const uint l = (uint)li;
            device const half* x_in  = act + fp.x_off[l];
            device const half* mg    = act + fp.mg_off[l];
            device const half* proj  = act + fp.proj_off[l];
            device const half* h0    = act + fp.h0_off[l];
            device const half* W_blk = weights_f16 + fp.w_blk_off[l];

            if (fp.rms_norm != 0u) {
                float2 u_rms[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint c = j * 8u + fr_c;
                    if (live) {
                        const float2 x_t  = float2(*(device const half2*)(x_in + tr * 32u + c));
                        const float2 fx_t = float2(*(device const half2*)(mg + tr * 32u + c));
                        const float2 g_t  = float2(*(device const half2*)(proj + tr * 96u + 64u + c));
                        u_rms[j] = g_t * fx_t + (1.0f - g_t) * x_t;
                    } else {
                        u_rms[j] = float2(0.0f);
                    }
                }
                fz_rmsnorm_bwd_inplace(dy_reg, u_rms);
            }

            float2  dfx[4], dg_l[4], kz[4], kh[4], A[4], B[4];
            ushort2 skip_bits[4];

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                const float2 dy_t = dy_reg[j];
                float2 x_t = float2(0.0f), fx_t = float2(0.0f), h_prev = float2(0.0f);
                float2 z = float2(0.0f), h_tilde = float2(0.0f), g = float2(0.0f);
                if (live) {
                    x_t     = float2(*(device const half2*)(x_in + tr * 32u + c));
                    fx_t    = float2(*(device const half2*)(mg + tr * 32u + c));
                    h_prev  = (t == 0u) ? float2(*(device const half2*)(h0 + (size_t)b * 32u + c))
                                        : float2(*(device const half2*)(mg + (tr - 1u) * 32u + c));
                    z       = float2(*(device const half2*)(proj + tr * 96u + c));
                    h_tilde = float2(*(device const half2*)(proj + tr * 96u + 32u + c));
                    g       = float2(*(device const half2*)(proj + tr * 96u + 64u + c));
                }
                dfx[j]            = dy_t * g;
                skip_bits[j]      = as_type<ushort2>(half2(dy_t * (1.0f - g))) ^ ushort2(opaque_zero);
                const float2 dgl  = dy_t * (fx_t - x_t) * g * (1.0f - g);
                dg_l[j]           = dgl;
                const float2 h_in = h_prev * keep;
                A[j]              = (1.0f - z) * keep;
                B[j]              = A[j] * dfx[j];
                kz[j]             = (h_tilde - h_in) * z * (1.0f - z);
                kh[j]             = z * (1.0f - h_tilde * h_tilde);
                *(threadgroup half2*)(sDP + row * 100u + 64u + c) = half2(dgl);
            }

            {
                float2 af[4], bf[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from1); bf[j] = simd_shuffle(B[j], from1); }
                if (fr_r + 1u < 8u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf[j] + B[j]; A[j] = A[j] * af[j]; }
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from2); bf[j] = simd_shuffle(B[j], from2); }
                if (fr_r + 2u < 8u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf[j] + B[j]; A[j] = A[j] * af[j]; }
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from4); bf[j] = simd_shuffle(B[j], from4); }
                if (fr_r + 4u < 8u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf[j] + B[j]; A[j] = A[j] * af[j]; }
                }
            }

            float2 carry_gain[4], base[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const float2 A_next = simd_shuffle(A[j], from1);
                const float2 B_next = simd_shuffle(B[j], from1);
                carry_gain[j] = (fr_r < 7u) ? A_next : float2(1.0f);
                base[j]       = dfx[j] + ((fr_r < 7u) ? B_next : float2(0.0f));
                if (fr_r == 0u) sMap[sgid * 16u + j * 4u + col_p] = float4(A[j], B[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float2 b_dz[4], b_dh[4], b_dg[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                float2 carry = float2(0.0f);
                for (uint later = cps - 1u; later > chunk; --later) {
                    const float4 m = sMap[(seq * cps + later) * 16u + j * 4u + col_p];
                    carry = m.xy * carry + m.zw;
                }
                const float2 dh  = base[j] + carry_gain[j] * carry;
                float2       dzl = dh * kz[j];
                float2       dhr = dh * kh[j];
                float2       dgl = dg_l[j];
                *(threadgroup half2*)(sDP + row * 100u + c)       = half2(dzl);
                *(threadgroup half2*)(sDP + row * 100u + 32u + c) = half2(dhr);
                if (live && t == 0u) {
                    const float4 m = sMap[sgid * 16u + j * 4u + col_p];
                    *(device float2*)(d_h0_all + ((size_t)l * MB + b) * 32u + c) = m.xy * carry + m.zw;
                }
                dzl += simd_shuffle_xor(dzl, 2u); dzl += simd_shuffle_xor(dzl, 4u); dzl += simd_shuffle_xor(dzl, 16u);
                dhr += simd_shuffle_xor(dhr, 2u); dhr += simd_shuffle_xor(dhr, 4u); dhr += simd_shuffle_xor(dhr, 16u);
                dgl += simd_shuffle_xor(dgl, 2u); dgl += simd_shuffle_xor(dgl, 4u); dgl += simd_shuffle_xor(dgl, 16u);
                b_dz[j] = dzl; b_dh[j] = dhr; b_dg[j] = dgl;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (fr_r == 0u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint c = j * 8u + fr_c;
                    *(threadgroup float2*)(sBiasSg + sgid * 96u + c)       = b_dz[j];
                    *(threadgroup float2*)(sBiasSg + sgid * 96u + 32u + c) = b_dh[j];
                    *(threadgroup float2*)(sBiasSg + sgid * 96u + 64u + c) = b_dg[j];
                }
            }

            simdgroup_float8x8 acc_x[4];
            for (uint j = 0u; j < 4u; ++j) acc_x[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint kk = 0u; kk < 96u; kk += 8u) {
                simdgroup_half8x8 af;
                simdgroup_load(af, sDP + (sgid * 8u) * 100u + kk, 100u);
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 bf;
                    simdgroup_load(bf, W_blk + kk * 32u + j * 8u, 32u);
                    simdgroup_multiply_accumulate(acc_x[j], af, bf, acc_x[j]);
                }
            }

            device float* w_part_l = dw_part_all + ((size_t)l * G + tgid) * 3072u;
            simdgroup_float8x8 acc_w[6];
            if (tile == t_start) {
                for (uint i = 0u; i < 6u; ++i) acc_w[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            } else {
                for (uint i = 0u; i < 6u; ++i) simdgroup_load(acc_w[i], w_part_l + (mh + i) * 256u + nb * 8u, 32u);
            }
            device const half* x_tile = x_in + tile_base * 32u;
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, x_tile + kk * 32u + nb * 8u, 32u);
                for (uint i = 0u; i < 6u; ++i) {
                    simdgroup_half8x8 af;
                    simdgroup_load(af, sDP + kk * 100u + (mh + i) * 8u, 100u, 0, true);
                    simdgroup_multiply_accumulate(acc_w[i], af, bf, acc_w[i]);
                }
            }
            for (uint i = 0u; i < 6u; ++i) simdgroup_store(acc_w[i], w_part_l + (mh + i) * 256u + nb * 8u, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lid < 96u) {
                float s = 0.0f;
                #pragma unroll
                for (uint sg = 0u; sg < 8u; ++sg) s += sBiasSg[sg * 96u + lid];
                b_acc[l] += s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);  // sBiasSg reads done before next layer/tile writes sMap

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                float2 v = reinterpret_cast<thread float2&>(acc_x[j].thread_elements()) + float2(as_type<half2>(skip_bits[j]));
                if (l > 0u) {
                    dy_reg[j] = live ? float2(half2(v)) : float2(0.0f);
                } else if (live) {
                    const float2 u = float2(*(device const half2*)(enc_u + gr * 32u + c)) + float2(b_enc[c], b_enc[c + 1u]);
                    const float2 s = fz_sigmoid2(u);
                    v = v * s * (1.0f + u * (1.0f - s));
                    *(device half2*)(out + gr * 32u + c) = half2(v);
                }
            }
        }
    }

    if (lid < 96u) {
        for (uint l = 0u; l < L; ++l) {
            db_part_all[((size_t)l * G + tgid) * 96u + lid] = b_acc[l];
        }
    }
}

// ============================================================================
// 512-Thread (16-Simdgroup) Zero-Spill Persistent 4-Layer FlashMinGRU Backward:
//   - Two 8-simdgroup half-TGs process 2 tiles in parallel during Scan & dX (100% SIMD utilization!),
//   - All 16 simdgroups split W_blk [96, 32] into 3 8x8 tiles/layer -> acc_w[4][3] = ONLY 24 float VGPRs!
//   - Keeps acc_w[4][3] 100% REGISTER-PINNED across all tiles [t_start, t_end), eliminating 115 MB/iter of
//     per-tile FP32 dw_part_all DRAM load/store thrashing!
// ============================================================================
kernel void mingru_flash_bwd_all_512_h32_f16(
    device half*                       act         [[buffer(0)]],
    device const half*                 weights_f16 [[buffer(1)]],
    device const float*                weights_f32 [[buffer(2)]],
    device const float*                dones       [[buffer(3)]],
    constant FusedFlashBwdAllParams&   fp          [[buffer(4)]],
    device float*                      d_h0_all    [[buffer(5)]],
    device float*                      dw_part_all [[buffer(6)]],
    device float*                      db_part_all [[buffer(7)]],
    device const uint*                 perm        [[buffer(8)]],
    device const half*                 h0_src      [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint MB = fp.MB, T = fp.T, G = fp.groups, L = fp.num_layers;
    if (tgid >= G || L == 0u || L > 4u) return;
    const uint cps = T >> 3;
    const uint spt = 64u / T;

    const uint half_tg = sgid >> 3;   // 0..1
    const uint sub_sg  = sgid & 7u;   // 0..7
    const uint fq      = lane >> 2;
    const uint fr_r    = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c    = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint col_p   = fr_c >> 1;
    const uint row     = sub_sg * 8u + fr_r;
    const uint seq     = sub_sg / cps;
    const uint chunk   = sub_sg % cps;
    const uint t       = chunk * 8u + fr_r;
    const uint nb      = sgid & 3u;           // 0..3 -> 4 col strips of 8 (= 32 cols)
    const uint mh      = (sgid >> 2) * 3u;    // 0,3,6,9 -> 4 row strips of 24 (= 96 rows)
    const ushort opaque_zero = (ushort)(fp.T >> 30);

    const ushort from1 = fz_lane_of(min(fr_r + 1u, 7u), col_p);
    const ushort from2 = fz_lane_of(min(fr_r + 2u, 7u), col_p);
    const ushort from4 = fz_lane_of(min(fr_r + 4u, 7u), col_p);

    // 31,744 B <= 32,768 B SRAM (512 threads = 16 simdgroups/core!):
    threadgroup float4  sDP4[1600];  // [2][64 * 100] half = 25,600 B
    threadgroup float4  sWk4[384];   // [2][8 * 16] float4 (4,096 B) aliased by sBiasSg [16 * 96] float (6,144 B)
    threadgroup half*   sDP0    = (threadgroup half*)sDP4;
    threadgroup half*   sDP1    = sDP0 + 6400u;
    threadgroup half*   sDP     = sDP0 + half_tg * 6400u;
    threadgroup float4* sMap    = sWk4 + half_tg * 128u;
    threadgroup float*  sBiasSg = (threadgroup float*)sWk4;

    device const half*  dy_in   = act + fp.dy_off;
    device const half*  enc_u   = act + fp.enc_u_off;
    device half*        out     = act + fp.out_off;
    device const float* b_enc   = weights_f32 + fp.b_enc_off;
    const bool          dy_tm   = fp.dy_time_major != 0u;
    const bool          perm_in = fp.perm_dones_h0 != 0u;
    const bool          contig  = fp.gae_contiguous != 0u;

    const uint t_start = (tgid * fp.tiles) / G;
    const uint t_end   = ((tgid + 1u) * fp.tiles) / G;

    simdgroup_float8x8 acc_w[4][3];
    for (uint l = 0u; l < 4u; ++l)
        for (uint i = 0u; i < 3u; ++i)
            acc_w[l][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float b_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (t_start >= t_end) {
        for (uint l = 0u; l < L; ++l) {
            device float* w_part = dw_part_all + ((size_t)l * G + tgid) * 3072u;
            for (uint idx = lid; idx < 3072u; idx += 512u) w_part[idx] = 0.0f;
            if (lid < 96u) db_part_all[((size_t)l * G + tgid) * 96u + lid] = 0.0f;
        }
        return;
    }

    for (uint tile0 = t_start; tile0 < t_end; tile0 += 2u) {
        const uint   my_tile   = tile0 + half_tg;
        const bool   has_t1    = (tile0 + 1u) < t_end;
        const bool   t_valid   = my_tile < t_end;
        const uint   b0        = my_tile * spt;
        const uint   b         = b0 + seq;
        const bool   live      = t_valid && (b < MB);
        const uint   src_b     = live ? (contig ? b : perm[b]) : 0u;
        const size_t gr        = (size_t)t * MB + b;
        const size_t dn_idx    = perm_in ? ((size_t)t * fp.src_envs + src_b) : gr;
        const size_t tile_base = (size_t)my_tile * 64u;
        const size_t tr        = tile_base + row;
        const float  keep      = (live && dones[dn_idx] != 0.0f) ? 0.0f : 1.0f;

        float2 dy_reg[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            dy_reg[j] = live ? float2(*(device const half2*)(dy_in + (dy_tm ? gr : tr) * 32u + c)) : float2(0.0f);
        }

        for (int li = (int)L - 1; li >= 0; --li) {
            const uint l = (uint)li;
            device const half* x_in  = act + fp.x_off[l];
            device const half* mg    = act + fp.mg_off[l];
            device const half* proj  = act + fp.proj_off[l];
            device const half* h0_l  = perm_in ? (h0_src + (size_t)l * fp.h0_src_stride) : (act + fp.h0_off[l]);
            const size_t       h0_b  = perm_in ? (size_t)src_b : (size_t)b;
            device const half* W_blk = weights_f16 + fp.w_blk_off[l];

            if (fp.rms_norm != 0u) {
                float2 u_rms[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint c = j * 8u + fr_c;
                    if (live) {
                        const float2 x_t  = float2(*(device const half2*)(x_in + tr * 32u + c));
                        const float2 fx_t = float2(*(device const half2*)(mg + tr * 32u + c));
                        const float2 g_t  = float2(*(device const half2*)(proj + tr * 96u + 64u + c));
                        u_rms[j] = g_t * fx_t + (1.0f - g_t) * x_t;
                    } else {
                        u_rms[j] = float2(0.0f);
                    }
                }
                fz_rmsnorm_bwd_inplace(dy_reg, u_rms);
            }

            float2  dfx[4], dg_l[4], kz[4], kh[4], A[4], B[4];
            ushort2 skip_bits[4];

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                const float2 dy_t = dy_reg[j];
                float2 x_t = float2(0.0f), fx_t = float2(0.0f), h_prev = float2(0.0f);
                float2 z = float2(0.0f), h_tilde = float2(0.0f), g = float2(0.0f);
                if (live) {
                    x_t     = float2(*(device const half2*)(x_in + tr * 32u + c));
                    fx_t    = float2(*(device const half2*)(mg + tr * 32u + c));
                    h_prev  = (t == 0u) ? float2(*(device const half2*)(h0_l + h0_b * 32u + c))
                                        : float2(*(device const half2*)(mg + (tr - 1u) * 32u + c));
                    z       = float2(*(device const half2*)(proj + tr * 96u + c));
                    h_tilde = float2(*(device const half2*)(proj + tr * 96u + 32u + c));
                    g       = float2(*(device const half2*)(proj + tr * 96u + 64u + c));
                }
                dfx[j]            = dy_t * g;
                skip_bits[j]      = as_type<ushort2>(half2(dy_t * (1.0f - g))) ^ ushort2(opaque_zero);
                const float2 dgl  = dy_t * (fx_t - x_t) * g * (1.0f - g);
                dg_l[j]           = dgl;
                const float2 h_in = h_prev * keep;
                A[j]              = (1.0f - z) * keep;
                B[j]              = A[j] * dfx[j];
                kz[j]             = (h_tilde - h_in) * z * (1.0f - z);
                kh[j]             = z * (1.0f - h_tilde * h_tilde);
                *(threadgroup half2*)(sDP + row * 100u + 64u + c) = half2(dgl);
            }

            {
                float2 af[4], bf[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from1); bf[j] = simd_shuffle(B[j], from1); }
                if (fr_r + 1u < 8u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf[j] + B[j]; A[j] = A[j] * af[j]; }
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from2); bf[j] = simd_shuffle(B[j], from2); }
                if (fr_r + 2u < 8u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf[j] + B[j]; A[j] = A[j] * af[j]; }
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from4); bf[j] = simd_shuffle(B[j], from4); }
                if (fr_r + 4u < 8u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf[j] + B[j]; A[j] = A[j] * af[j]; }
                }
            }

            float2 carry_gain[4], base[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const float2 A_next = simd_shuffle(A[j], from1);
                const float2 B_next = simd_shuffle(B[j], from1);
                carry_gain[j] = (fr_r < 7u) ? A_next : float2(1.0f);
                base[j]       = dfx[j] + ((fr_r < 7u) ? B_next : float2(0.0f));
                if (fr_r == 0u) sMap[sub_sg * 16u + j * 4u + col_p] = float4(A[j], B[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float2 b_dz[4], b_dh[4], b_dg[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                float2 carry = float2(0.0f);
                for (uint later = cps - 1u; later > chunk; --later) {
                    const float4 m = sMap[(seq * cps + later) * 16u + j * 4u + col_p];
                    carry = m.xy * carry + m.zw;
                }
                const float2 dh  = base[j] + carry_gain[j] * carry;
                float2       dzl = dh * kz[j];
                float2       dhr = dh * kh[j];
                float2       dgl = dg_l[j];
                *(threadgroup half2*)(sDP + row * 100u + c)       = half2(dzl);
                *(threadgroup half2*)(sDP + row * 100u + 32u + c) = half2(dhr);
                if (live && t == 0u) {
                    const float4 m = sMap[sub_sg * 16u + j * 4u + col_p];
                    *(device float2*)(d_h0_all + ((size_t)l * MB + b) * 32u + c) = m.xy * carry + m.zw;
                }
                dzl += simd_shuffle_xor(dzl, 2u); dzl += simd_shuffle_xor(dzl, 4u); dzl += simd_shuffle_xor(dzl, 16u);
                dhr += simd_shuffle_xor(dhr, 2u); dhr += simd_shuffle_xor(dhr, 4u); dhr += simd_shuffle_xor(dhr, 16u);
                dgl += simd_shuffle_xor(dgl, 2u); dgl += simd_shuffle_xor(dgl, 4u); dgl += simd_shuffle_xor(dgl, 16u);
                b_dz[j] = dzl; b_dh[j] = dhr; b_dg[j] = dgl;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (fr_r == 0u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint c = j * 8u + fr_c;
                    *(threadgroup float2*)(sBiasSg + sgid * 96u + c)       = b_dz[j];
                    *(threadgroup float2*)(sBiasSg + sgid * 96u + 32u + c) = b_dh[j];
                    *(threadgroup float2*)(sBiasSg + sgid * 96u + 64u + c) = b_dg[j];
                }
            }

            simdgroup_float8x8 acc_x[4];
            for (uint j = 0u; j < 4u; ++j) acc_x[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (t_valid) {
                #pragma unroll
                for (uint kk = 0u; kk < 96u; kk += 8u) {
                    simdgroup_half8x8 af;
                    simdgroup_load(af, sDP + (sub_sg * 8u) * 100u + kk, 100u);
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_half8x8 bf;
                        simdgroup_load(bf, W_blk + kk * 32u + j * 8u, 32u);
                        simdgroup_multiply_accumulate(acc_x[j], af, bf, acc_x[j]);
                    }
                }
            }

            // All 16 simdgroups accumulate dW_blk across tile0 (and tile1 if valid) in registers — ZERO DRAM spills!
            {
                device const half* x_t0 = x_in + ((size_t)tile0 * 64u) * 32u;
                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 bf;
                    simdgroup_load(bf, x_t0 + kk * 32u + nb * 8u, 32u);
                    for (uint i = 0u; i < 3u; ++i) {
                        simdgroup_half8x8 af;
                        simdgroup_load(af, sDP0 + kk * 100u + (mh + i) * 8u, 100u, 0, true);
                        simdgroup_multiply_accumulate(acc_w[l][i], af, bf, acc_w[l][i]);
                    }
                }
            }
            if (has_t1) {
                device const half* x_t1 = x_in + ((size_t)(tile0 + 1u) * 64u) * 32u;
                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 bf;
                    simdgroup_load(bf, x_t1 + kk * 32u + nb * 8u, 32u);
                    for (uint i = 0u; i < 3u; ++i) {
                        simdgroup_half8x8 af;
                        simdgroup_load(af, sDP1 + kk * 100u + (mh + i) * 8u, 100u, 0, true);
                        simdgroup_multiply_accumulate(acc_w[l][i], af, bf, acc_w[l][i]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lid < 96u) {
                const uint sg_end = has_t1 ? 16u : 8u;
                float s = 0.0f;
                for (uint sg = 0u; sg < sg_end; ++sg) s += sBiasSg[sg * 96u + lid];
                b_acc[l] += s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                float2 v = reinterpret_cast<thread float2&>(acc_x[j].thread_elements()) + float2(as_type<half2>(skip_bits[j]));
                if (l > 0u) {
                    dy_reg[j] = live ? float2(half2(v)) : float2(0.0f);
                } else if (live) {
                    const float2 u = float2(*(device const half2*)(enc_u + gr * 32u + c)) + float2(b_enc[c], b_enc[c + 1u]);
                    const float2 s = fz_sigmoid2(u);
                    v = v * s * (1.0f + u * (1.0f - s));
                    *(device half2*)(out + gr * 32u + c) = half2(v);
                }
            }
        }
    }

    // Flush persistent acc_w[0..L-1][0..2] and b_acc[0..L-1] ONCE!
    for (uint l = 0u; l < L; ++l) {
        device float* w_part_l = dw_part_all + ((size_t)l * G + tgid) * 3072u;
        for (uint i = 0u; i < 3u; ++i) {
            simdgroup_store(acc_w[l][i], w_part_l + (mh + i) * 256u + nb * 8u, 32u);
        }
    }
    if (lid < 96u) {
        for (uint l = 0u; l < L; ++l) {
            db_part_all[((size_t)l * G + tgid) * 96u + lid] = b_acc[l];
        }
    }
}

kernel void mingru_bwd_reduce_all(
    device const float*             dw_part [[buffer(0)]],
    device const float*             db_part [[buffer(1)]],
    device float*                   grads   [[buffer(2)]],
    constant FusedBwdReduceAllParams& p     [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    constexpr uint kPerLayer = 3072u + 96u;
    const uint l = tid / kPerLayer;
    if (l >= p.num_layers) return;
    const uint idx = tid - l * kPerLayer;
    const uint G   = p.groups;
    if (idx < 3072u) {
        device const float* base = dw_part + (size_t)l * G * 3072u + idx;
        float sum = 0.0f;
        for (uint g = 0u; g < G; ++g) sum += base[(size_t)g * 3072u];
        grads[p.d_w_off[l] + idx] = sum * p.scale;
    } else {
        const uint m = idx - 3072u;
        device const float* base = db_part + (size_t)l * G * 96u + m;
        float sum = 0.0f;
        for (uint g = 0u; g < G; ++g) sum += base[(size_t)g * 96u];
        grads[p.d_b_off[l] + m] = sum * p.scale;
    }
}

// ============================================================================
// Single-Pass Fused Actor Head + PPO Clipped Policy/Value Loss + Head dX/dW/db (--fused-heads):
//   - 256 threads = 64 samples/tile x 4 lanes/sample (8 halves of H=32 per lane, zero barriers in tile loop!)
//   - Eliminates t_logits, t_d_logits, t_d_values DRAM traffic and 8 separate head/loss dispatches per minibatch
//   - Writes t_d_cur in tile-contiguous [tiles, 64, 32] order when --fused-scan is active so top layer L-1 also reads
//     tile-contiguously
// ============================================================================
kernel void mingru_heads_ppo_loss_bwd_h32_f16(
    device half*                    act          [[buffer(0)]],
    device const half*              weights_f16  [[buffer(1)]],
    device const float*             weights_f32  [[buffer(2)]],
    device const float*             values       [[buffer(3)]],
    device const void*              actions      [[buffer(4)]],
    device const float*             old_logprobs [[buffer(5)]],
    device const float*             old_values   [[buffer(6)]],
    device const float*             advantages   [[buffer(7)]],
    device const float*             returns      [[buffer(8)]],
    device const PpoMetricsBuf*     metrics      [[buffer(9)]],
    device const uint8_t*           mb_masks     [[buffer(10)]],
    device float*                   dw_part      [[buffer(11)]],
    device float*                   logits_out   [[buffer(12)]],
    constant FusedHeadsPpoParams&   fp           [[buffer(13)]],
    constant PpoLossParams&         pp           [[buffer(14)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= fp.groups) return;

    const uint   sample_r  = lid >> 2;
    const uint   sub       = lid & 3u;
    const ushort head_lane = (ushort)(lane & ~3u);
    const uint   O         = pp.actor_out_dim;
    const uint   spt       = 64u / fp.T;

    // 10.6 KB SRAM (< 16 KB -> 2-3 TGs/core on M4): zero barriers inside the tile loop!
    threadgroup float4 sWa[8][8];
    threadgroup float  s_ba[8];
    threadgroup float4 s_dWa[8][8][8];
    threadgroup float  s_dba[8][8];
    threadgroup float  s_dwc[8][32];
    threadgroup float  s_m_sg[6][8];

    device const half*  W_act = weights_f16 + fp.w_act_off;
    device const float* b_act = weights_f32 + fp.b_act_off;
    device const half*  W_crt = weights_f16 + fp.w_crt_off;
    device const half*  x_top = act + fp.x_top_off;
    device half*        d_cur = act + fp.d_cur_off;

    if (lid < 64u) {
        const uint a  = lid >> 3;
        const uint c4 = lid & 7u;
        sWa[a][c4] = (a < O) ? float4(*(device const half4*)(W_act + (size_t)a * 32u + c4 * 4u)) : float4(0.0f);
    }
    if (lid < 8u) s_ba[lid] = (lid < O) ? b_act[lid] : 0.0f;
    for (uint idx = lid; idx < 512u; idx += 256u) ((threadgroup float4*)s_dWa)[idx] = float4(0.0f);
    if (lid < 64u) ((threadgroup float*)s_dba)[lid] = 0.0f;

    const float4 wc0 = float4(*(device const half4*)(W_crt + sub * 8u));
    const float4 wc1 = float4(*(device const half4*)(W_crt + sub * 8u + 4u));
    float4 dwc0 = float4(0.0f), dwc1 = float4(0.0f);
    float  dbc = 0.0f;
    float  acc_pg = 0.0f, acc_vf = 0.0f, acc_ent = 0.0f, acc_kl = 0.0f, acc_cf = 0.0f;
    const float adv_mean    = (pp.normalize_adv != 0u) ? metrics->adv_mean : 0.0f;
    const float adv_inv_std = (pp.normalize_adv != 0u) ? metrics->adv_inv_std : 1.0f;
    const bool  tile_x      = fp.tile_x != 0u;
    const bool  tile_dy     = fp.tile_dy != 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_tiles = (fp.MB + spt - 1u) / spt;
    const uint t_start     = (tgid * total_tiles) / fp.groups;
    const uint t_end       = ((tgid + 1u) * total_tiles) / fp.groups;
    for (uint tile = t_start; tile < t_end; ++tile) {
        const uint b0 = tile * spt;
        if (b0 >= fp.MB) break;
        const uint   seq  = sample_r / fp.T;
        const uint   t    = sample_r % fp.T;
        const uint   b    = b0 + seq;
        const bool   live = b < fp.MB;
        const size_t gr   = (size_t)t * fp.MB + b;
        const size_t tr   = (size_t)tile * 64u + sample_r;
        const size_t xr   = tile_x ? tr : gr;

        float4 x0 = float4(0.0f), x1 = float4(0.0f);
        if (live) {
            x0 = float4(*(device const half4*)(x_top + xr * 32u + sub * 8u));
            x1 = float4(*(device const half4*)(x_top + xr * 32u + sub * 8u + 4u));
        }

        float logits_reg[8];
        for (uint a = 0u; a < O; ++a) {
            float s = dot(x0, sWa[a][sub * 2u + 0u]) + dot(x1, sWa[a][sub * 2u + 1u]);
            s += simd_shuffle_xor(s, 1u);
            s += simd_shuffle_xor(s, 2u);
            const float la = s + s_ba[a];
            logits_reg[a] = la;
            if (fp.write_logits != 0u && live && sub == 0u) logits_out[gr * O + a] = la;
        }

        float dl_reg[8];
        for (uint a = 0u; a < O; ++a) dl_reg[a] = 0.0f;
        float dv_f = 0.0f;

        if (live && sub == 0u) {
            const float clip_c = pp.clip_coef;
            const float vf_c   = pp.vf_coef;
            const float ent_c  = pp.ent_coef;
            const float gscale = pp.grad_scale;
            const float adv    = (advantages[gr] - adv_mean) * adv_inv_std;
            const uint  K      = pp.action_branches;
            device const int32_t* act_i = (device const int32_t*)actions + gr * K;

            float   probs[8], logps[8], br_ent[8];
            uint8_t legal_arr[8];
            float   new_lp = 0.0f, ent = 0.0f;
            uint    off = 0u;
            for (uint br = 0u; br < K; ++br) {
                const uint bs = pp.branch_sizes[br];
                bool any_legal = false;
                if (pp.use_action_mask != 0u) {
                    for (uint a = 0u; a < bs; ++a) {
                        if (mb_masks[gr * O + off + a] != 0u) { any_legal = true; break; }
                    }
                }
                const bool apply_mask = (pp.use_action_mask != 0u) && any_legal;
                float max_l = -1e30f;
                for (uint a = 0u; a < bs; ++a) {
                    const uint8_t lg = (!apply_mask || mb_masks[gr * O + off + a] != 0u) ? 1u : 0u;
                    legal_arr[off + a] = lg;
                    if (lg != 0u && logits_reg[off + a] > max_l) max_l = logits_reg[off + a];
                }
                float sum_e = 0.0f;
                for (uint a = 0u; a < bs; ++a) {
                    if (legal_arr[off + a] != 0u) sum_e += exp(logits_reg[off + a] - max_l);
                }
                const float lse = max_l + log(sum_e);
                float eb = 0.0f;
                for (uint a = 0u; a < bs; ++a) {
                    if (legal_arr[off + a] != 0u) {
                        const float lp = logits_reg[off + a] - lse;
                        const float pr = exp(lp);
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
                off += bs;
            }

            const float log_ratio     = new_lp - old_logprobs[gr];
            const float ratio         = exp(clamp(log_ratio, -20.0f, 20.0f));
            const float approx_kl     = (ratio - 1.0f) - log_ratio;
            const float clipfrac      = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;
            const float pg1           = -adv * ratio;
            const bool  pg_is_clipped = fabs(ratio - 1.0f) > clip_c;
            const float pg2           = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
            const float pg_loss       = (pg_is_clipped && pg2 > pg1) ? pg2 : pg1;
            const float g_logp        = (pg_is_clipped && pg2 > pg1) ? 0.0f : (-adv * ratio);

            off = 0u;
            for (uint br = 0u; br < K; ++br) {
                const uint  bs     = pp.branch_sizes[br];
                const uint  chosen = (uint)act_i[br];
                const float eb     = br_ent[br];
                for (uint a = 0u; a < bs; ++a) {
                    if (legal_arr[off + a] != 0u) {
                        const float ind = (a == chosen) ? 1.0f : 0.0f;
                        const float dl  = g_logp * (ind - probs[off + a]) + ent_c * probs[off + a] * (logps[off + a] + eb);
                        dl_reg[off + a] = float(half(clamp(dl * gscale, -1024.0f, 1024.0f)));
                    }
                }
                off += bs;
            }

            const float val              = values[gr];
            const float old_v            = (pp.use_symlog != 0u) ? fz_symlog(old_values[gr]) : old_values[gr];
            const float ret              = (pp.use_symlog != 0u) ? fz_symlog(returns[gr])    : returns[gr];
            const float v_diff           = val - ret;
            const float v_loss_unclipped = v_diff * v_diff;
            const float v_clip_c         = (pp.vf_clip_coef > 0.0f) ? pp.vf_clip_coef : clip_c;
            const bool  v_is_clipped     = fabs(val - old_v) > v_clip_c;
            const float v_clipped        = old_v + clamp(val - old_v, -v_clip_c, v_clip_c);
            const float v_diff_clipped   = v_clipped - ret;
            const float v_loss_clipped   = v_diff_clipped * v_diff_clipped;
            const float vf_loss = 0.5f * ((v_is_clipped && v_loss_clipped > v_loss_unclipped) ? v_loss_clipped : v_loss_unclipped);
            const float dv_raw  = (v_is_clipped && v_loss_clipped > v_loss_unclipped) ? 0.0f : (vf_c * v_diff);
            dv_f = float(half(clamp(dv_raw * gscale, -1024.0f, 1024.0f)));

            acc_pg  += pg_loss;
            acc_vf  += vf_loss;
            acc_ent += ent;
            acc_kl  += approx_kl;
            acc_cf  += clipfrac;
            dbc     += dv_f;
        }

        dv_f = simd_shuffle(dv_f, head_lane);
        dwc0 += dv_f * x0;
        dwc1 += dv_f * x1;
        float4 dx0 = dv_f * wc0;
        float4 dx1 = dv_f * wc1;

        for (uint a = 0u; a < O; ++a) {
            const float dla = simd_shuffle(dl_reg[a], head_lane);
            dx0 += dla * sWa[a][sub * 2u + 0u];
            dx1 += dla * sWa[a][sub * 2u + 1u];
            float4 p0 = dla * x0;
            float4 p1 = dla * x1;
            p0 += simd_shuffle_xor(p0, 4u);  p1 += simd_shuffle_xor(p1, 4u);
            p0 += simd_shuffle_xor(p0, 8u);  p1 += simd_shuffle_xor(p1, 8u);
            p0 += simd_shuffle_xor(p0, 16u); p1 += simd_shuffle_xor(p1, 16u);
            if (lane < 4u) {
                s_dWa[sgid][a][sub * 2u + 0u] += p0;
                s_dWa[sgid][a][sub * 2u + 1u] += p1;
            }
            float dba = (sub == 0u) ? dla : 0.0f;
            dba = simd_sum(dba);
            if (lane == 0u) s_dba[sgid][a] += dba;
        }

        if (fp.do_silu != 0u && live) {
            device const half*  enc_u = act + fp.enc_u_off;
            device const float* b_enc = weights_f32 + fp.b_enc_off;
            const float4 u0 = float4(*(device const half4*)(enc_u + gr * 32u + sub * 8u)) + *(device const float4*)(b_enc + sub * 8u);
            const float4 u1 = float4(*(device const half4*)(enc_u + gr * 32u + sub * 8u + 4u)) + *(device const float4*)(b_enc + sub * 8u + 4u);
            const float4 s0 = 1.0f / (1.0f + exp(-u0));
            const float4 s1 = 1.0f / (1.0f + exp(-u1));
            dx0 = dx0 * s0 * (1.0f + u0 * (1.0f - s0));
            dx1 = dx1 * s1 * (1.0f + u1 * (1.0f - s1));
        }

        const size_t dyr = tile_dy ? tr : gr;
        if (tile_dy || live) {
            *(device half4*)(d_cur + dyr * 32u + sub * 8u)      = live ? half4(dx0) : half4(0.0h);
            *(device half4*)(d_cur + dyr * 32u + sub * 8u + 4u) = live ? half4(dx1) : half4(0.0h);
        }
    }

    dwc0 += simd_shuffle_xor(dwc0, 4u);  dwc1 += simd_shuffle_xor(dwc1, 4u);
    dwc0 += simd_shuffle_xor(dwc0, 8u);  dwc1 += simd_shuffle_xor(dwc1, 8u);
    dwc0 += simd_shuffle_xor(dwc0, 16u); dwc1 += simd_shuffle_xor(dwc1, 16u);
    if (lane < 4u) {
        *(threadgroup float4*)(s_dwc[sgid] + sub * 8u)      = dwc0;
        *(threadgroup float4*)(s_dwc[sgid] + sub * 8u + 4u) = dwc1;
    }
    const float sg_pg  = simd_sum(acc_pg);
    const float sg_vf  = simd_sum(acc_vf);
    const float sg_ent = simd_sum(acc_ent);
    const float sg_kl  = simd_sum(acc_kl);
    const float sg_cf  = simd_sum(acc_cf);
    const float sg_dbc = simd_sum(dbc);
    if (lane == 0u) {
        s_m_sg[0][sgid] = sg_pg;
        s_m_sg[1][sgid] = sg_vf;
        s_m_sg[2][sgid] = sg_ent;
        s_m_sg[3][sgid] = sg_kl;
        s_m_sg[4][sgid] = sg_cf;
        s_m_sg[5][sgid] = sg_dbc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = dw_part + (size_t)tgid * 320u;
    threadgroup const float* dwa_f = (threadgroup const float*)s_dWa;
    if (lid < O * 32u) {
        const uint a = lid >> 5;
        const uint c = lid & 31u;
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < 8u; ++sg) sum += dwa_f[(sg * 8u + a) * 32u + c];
        dst[lid] = sum;
    }
    if (lid < O) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < 8u; ++sg) sum += s_dba[sg][lid];
        dst[256u + lid] = sum;
    }
    if (lid < 32u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < 8u; ++sg) sum += s_dwc[sg][lid];
        dst[264u + lid] = sum;
    }
    if (lid < 6u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < 8u; ++sg) sum += s_m_sg[lid][sg];
        dst[(lid == 5u) ? 296u : (297u + lid)] = sum;
    }
}

kernel void mingru_heads_ppo_finalize(
    device const float*           dw_part [[buffer(0)]],
    device float*                 grads   [[buffer(1)]],
    device PpoMetricsBuf*         metrics [[buffer(2)]],
    constant FusedHeadsPpoParams& fp      [[buffer(3)]],
    constant PpoLossParams&       pp      [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]]
) {
    const uint  O     = pp.actor_out_dim;
    const uint  G     = fp.groups;
    const float sc    = fp.db_scale;
    const float inv_N = 1.0f / float(pp.N);

    for (uint e = lid; e < 302u; e += 256u) {
        if (e < 256u && e >= O * 32u) continue;
        if (e >= 256u && e < 264u && (e - 256u) >= O) continue;
        float sum = 0.0f;
        for (uint g = 0u; g < G; ++g) sum += dw_part[(size_t)g * 320u + e];
        if (e < 256u) {
            grads[fp.dw_act_off + e] = sum * sc;
        } else if (e < 264u) {
            grads[fp.db_act_off + (e - 256u)] = sum * sc;
        } else if (e < 296u) {
            grads[fp.dw_crt_off + (e - 264u)] = sum * sc;
        } else if (e == 296u) {
            grads[fp.db_crt_off] = sum * sc;
        } else if (e == 297u) {
            metrics->pg_loss = sum * inv_N;
        } else if (e == 298u) {
            metrics->vf_loss = sum * inv_N;
        } else if (e == 299u) {
            metrics->ent_loss = sum * inv_N;
        } else if (e == 300u) {
            metrics->approx_kl = sum * inv_N;
        } else if (e == 301u) {
            metrics->clipfrac = sum * inv_N;
        }
    }
}

// ============================================================================
// 32-Bin HL-Gauss Distributional Critic + Actor PPO Loss + Heads Backward (11.4 KB SRAM -> 2 TGs/core on M4!)
// Evaluates W_critic[32, 32], Critic dX[64, 32], and dW_critic[32, 32] on M4's simdgroup_half8x8 matrix units,
// computes Gaussian-smoothed histogram targets q_k on [-16, +16] via Chebyshev erf (< 2.8e-7 err), and emits
// Fisher-normalized bounded analytic logit gradients dz_k = vf_coef * grad_scale * sigma^2 * (p_k - q_k).
// ============================================================================
kernel void mingru_heads_ppo_loss_bwd_hl_h32_f16(
    device half*                  act          [[buffer(0)]],
    device const half*            weights_f16  [[buffer(1)]],
    device const float*           weights_f32  [[buffer(2)]],
    device const float*           values       [[buffer(3)]],
    device const void*            actions      [[buffer(4)]],
    device const float*           old_logprobs [[buffer(5)]],
    device const float*           old_values   [[buffer(6)]],
    device const float*           advantages   [[buffer(7)]],
    device const float*           returns      [[buffer(8)]],
    device const PpoMetricsBuf*   metrics      [[buffer(9)]],
    device const uint8_t*         mb_masks     [[buffer(10)]],
    device float*                 dw_part      [[buffer(11)]],
    device float*                 logits_out   [[buffer(12)]],
    constant FusedHeadsPpoParams& fp           [[buffer(13)]],
    constant PpoLossParams&       pp           [[buffer(14)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)values; (void)old_values;
    if (tgid >= fp.groups) return;

    const uint   sample_r  = lid >> 2;
    const uint   sub       = lid & 3u;
    const ushort head_lane = (ushort)(lane & ~3u);
    const uint   O         = pp.actor_out_dim;
    const uint   spt       = 64u / fp.T;

    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint row  = sgid * 8u + fr_r;
    const uint dw_m = (sgid >> 2) * 16u;
    const uint dw_n = (sgid & 3u) * 8u;

    // 11,712 B SRAM (<= 16 KB -> full 2 TGs/core occupancy on Apple M4):
    //   sArena (9,216 B): sX[64][36] half (4,608 B) + sDZ[64][36] half (4,608 B), aliased as sDX_f32[64][36] float
    //   sWa[8][8] float4 (1,024 B), s_ba[8] (32 B), s_dba[8][8] (256 B), s_dbc[8][32] (1,024 B), s_m_sg[5][8] (160 B)
    threadgroup float4 sArena4[576];
    threadgroup half*  sX      = (threadgroup half*)sArena4;
    threadgroup half*  sDZ     = sX + 64u * 36u;
    threadgroup float* sDX_f32 = (threadgroup float*)sArena4;
    threadgroup float4 sWa[8][8];
    threadgroup float  s_ba[8];
    threadgroup float  s_dba[8][8];
    threadgroup float  s_dbc[8][32];
    threadgroup float  s_m_sg[5][8];

    device const half*  W_act = weights_f16 + fp.w_act_off;
    device const float* b_act = weights_f32 + fp.b_act_off;
    device const half*  W_crt = weights_f16 + fp.w_crt_off;
    device const float* b_crt = weights_f32 + fp.b_crt_off;
    device const half*  x_top = act + fp.x_top_off;
    device half*        d_cur = act + fp.d_cur_off;

    if (lid < 64u) {
        const uint a  = lid >> 3;
        const uint c4 = lid & 7u;
        sWa[a][c4] = (a < O) ? float4(*(device const half4*)(W_act + (size_t)a * 32u + c4 * 4u)) : float4(0.0f);
    }
    if (lid < 8u) s_ba[lid] = (lid < O) ? b_act[lid] : 0.0f;
    if (lid < 64u) ((threadgroup float*)s_dba)[lid] = 0.0f;

    float4 dwa_acc0 = float4(0.0f), dwa_acc1 = float4(0.0f);
    simdgroup_float8x8 acc_dwc[2];
    acc_dwc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_dwc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float2 dbc_pair[4] = {float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f)};

    float acc_pg = 0.0f, acc_vf = 0.0f, acc_ent = 0.0f, acc_kl = 0.0f, acc_cf = 0.0f;
    const float adv_mean    = (pp.normalize_adv != 0u) ? metrics->adv_mean : 0.0f;
    const float adv_inv_std = (pp.normalize_adv != 0u) ? metrics->adv_inv_std : 1.0f;
    const bool  tile_x      = fp.tile_x != 0u;
    const bool  tile_dy     = fp.tile_dy != 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_tiles = (fp.MB + spt - 1u) / spt;
    const uint t_start     = (tgid * total_tiles) / fp.groups;
    const uint t_end       = ((tgid + 1u) * total_tiles) / fp.groups;
    for (uint tile = t_start; tile < t_end; ++tile) {
        const uint b0 = tile * spt;
        if (b0 >= fp.MB) break;

        // Load x_top[64, 32] into registers x0, x1 AND SRAM sX[64][36].
        const uint   seq  = sample_r / fp.T;
        const uint   t    = sample_r % fp.T;
        const uint   b    = b0 + seq;
        const bool   live = b < fp.MB;
        const size_t gr   = (size_t)t * fp.MB + b;
        const size_t tr   = (size_t)tile * 64u + sample_r;
        const size_t xr   = tile_x ? tr : gr;

        half4 hx0 = half4(0.0h), hx1 = half4(0.0h);
        if (live) {
            hx0 = *(device const half4*)(x_top + xr * 32u + sub * 8u);
            hx1 = *(device const half4*)(x_top + xr * 32u + sub * 8u + 4u);
        }
        *(threadgroup half4*)(sX + sample_r * 36u + sub * 8u)      = hx0;
        *(threadgroup half4*)(sX + sample_r * 36u + sub * 8u + 4u) = hx1;
        const float4 x0 = float4(hx0), x1 = float4(hx1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. Tensor-Core 32-Bin Critic Forward: acc_c[4] = sX[64, 32] @ W_crt[32, 32]^T
        simdgroup_float8x8 acc_c[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) acc_c[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 af;
            simdgroup_load(af, sX + (sgid * 8u) * 36u + kk, 36u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, W_crt + (size_t)(j * 8u) * 32u + kk, 32u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc_c[j], af, bf, acc_c[j]);
            }
        }

        // Row `row = sgid * 8 + fr_r` HL-Gauss target q_k, cross-entropy loss, and analytic dz_k = vf_c * gscale * (p_k - q_k).
        const uint   r_seq  = row / fp.T;
        const uint   r_t    = row % fp.T;
        const uint   r_b    = b0 + r_seq;
        const bool   r_live = (r_b < fp.MB);
        const size_t r_gr   = (size_t)r_t * fp.MB + r_b;

        float2 z_p[4];
        float  max_z = -1e30f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            z_p[j] = reinterpret_cast<thread float2&>(acc_c[j].thread_elements()) + float2(b_crt[c], b_crt[c + 1u]);
            max_z  = max(max_z, max(z_p[j].x, z_p[j].y));
        }
        max_z = max(max_z, simd_shuffle_xor(max_z, 1u));
        max_z = max(max_z, simd_shuffle_xor(max_z, 8u));

        float sum_e = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float2 ev = exp(z_p[j] - max_z);
            sum_e += ev.x + ev.y;
        }
        sum_e += simd_shuffle_xor(sum_e, 1u);
        sum_e += simd_shuffle_xor(sum_e, 8u);
        const float lse_z = max_z + log(max(sum_e, 1e-20f));

        const float y_sym  = r_live ? clamp(returns[r_gr], HL_V_MIN, HL_V_MAX) : 0.0f;
        const float cdf_lo = 0.5f * mp_erf_f32((HL_V_MIN - y_sym) * HL_INV_SQRT2_SIGMA);
        const float cdf_hi = 0.5f * mp_erf_f32((HL_V_MAX - y_sym) * HL_INV_SQRT2_SIGMA);
        const float inv_Zq = 1.0f / max(cdf_hi - cdf_lo, 1e-12f);
        const float vf_s   = pp.vf_coef * pp.grad_scale * HL_SIGMA_SQ;

        float vf_part = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint  c   = j * 8u + fr_c;
            const float e0  = HL_V_MIN + float(c) * HL_DELTA;
            const float c0  = 0.5f * mp_erf_f32((e0 - y_sym) * HL_INV_SQRT2_SIGMA);
            const float c1  = 0.5f * mp_erf_f32((e0 + HL_DELTA - y_sym) * HL_INV_SQRT2_SIGMA);
            const float c2  = 0.5f * mp_erf_f32((e0 + 2.0f * HL_DELTA - y_sym) * HL_INV_SQRT2_SIGMA);
            const float2 q  = float2(max(0.0f, c1 - c0), max(0.0f, c2 - c1)) * inv_Zq;
            const float2 lp = z_p[j] - lse_z;
            const float2 pr = exp(lp);
            vf_part -= dot(q, lp);
            const half2 h_dz = r_live ? half2(clamp((pr - q) * vf_s, float2(-1024.0f), float2(1024.0f))) : half2(0.0h);
            dbc_pair[j] += float2(h_dz);
            *(threadgroup half2*)(sDZ + row * 36u + c) = h_dz;
        }
        vf_part += simd_shuffle_xor(vf_part, 1u);
        vf_part += simd_shuffle_xor(vf_part, 8u);
        if (r_live && fr_c == 0u) acc_vf += vf_part * HL_SIGMA_SQ;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Tensor-Core Critic Backward: acc_dx[4] = sDZ[64, 32] @ W_crt[32, 32], acc_dwc[2] += sDZ^T @ sX
        simdgroup_float8x8 acc_dx[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) acc_dx[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 af;
            simdgroup_load(af, sDZ + (sgid * 8u) * 36u + kk, 36u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, W_crt + (size_t)kk * 32u + j * 8u, 32u);
                simdgroup_multiply_accumulate(acc_dx[j], af, bf, acc_dx[j]);
            }
        }
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 bf;
            simdgroup_load(bf, sX + kk * 36u + dw_n, 36u);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                simdgroup_half8x8 af;
                simdgroup_load(af, sDZ + kk * 36u + (dw_m + i * 8u), 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc_dwc[i], af, bf, acc_dwc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            *(threadgroup float2*)(sDX_f32 + row * 36u + c) = reinterpret_cast<thread float2&>(acc_dx[j].thread_elements());
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Actor Head Forward + Clipped Surrogate PPO Policy Loss + Actor Backward
        float logits_reg[8];
        for (uint a = 0u; a < O; ++a) {
            float s = dot(x0, sWa[a][sub * 2u + 0u]) + dot(x1, sWa[a][sub * 2u + 1u]);
            s += simd_shuffle_xor(s, 1u);
            s += simd_shuffle_xor(s, 2u);
            const float la = s + s_ba[a];
            logits_reg[a] = la;
            if (fp.write_logits != 0u && live && sub == 0u) logits_out[gr * O + a] = la;
        }

        float dl_reg[8];
        for (uint a = 0u; a < O; ++a) dl_reg[a] = 0.0f;

        if (live && sub == 0u) {
            const float clip_c = pp.clip_coef;
            const float ent_c  = pp.ent_coef;
            const float gscale = pp.grad_scale;
            const float adv    = (advantages[gr] - adv_mean) * adv_inv_std;
            const uint  K_br   = pp.action_branches;
            device const int32_t* act_i = (device const int32_t*)actions + gr * K_br;

            float   probs[8], logps[8], br_ent[8];
            uint8_t legal_arr[8];
            float   new_lp = 0.0f, ent = 0.0f;
            uint    off = 0u;
            for (uint br = 0u; br < K_br; ++br) {
                const uint bs = pp.branch_sizes[br];
                bool any_legal = false;
                if (pp.use_action_mask != 0u) {
                    for (uint a = 0u; a < bs; ++a) {
                        if (mb_masks[gr * O + off + a] != 0u) { any_legal = true; break; }
                    }
                }
                const bool apply_mask = (pp.use_action_mask != 0u) && any_legal;
                float max_l = -1e30f;
                for (uint a = 0u; a < bs; ++a) {
                    const uint8_t lg = (!apply_mask || mb_masks[gr * O + off + a] != 0u) ? 1u : 0u;
                    legal_arr[off + a] = lg;
                    if (lg != 0u && logits_reg[off + a] > max_l) max_l = logits_reg[off + a];
                }
                float sum_ea = 0.0f;
                for (uint a = 0u; a < bs; ++a) {
                    if (legal_arr[off + a] != 0u) sum_ea += exp(logits_reg[off + a] - max_l);
                }
                const float lse = max_l + log(sum_ea);
                float eb_v = 0.0f;
                for (uint a = 0u; a < bs; ++a) {
                    if (legal_arr[off + a] != 0u) {
                        const float lp = logits_reg[off + a] - lse;
                        const float pr = exp(lp);
                        logps[off + a] = lp;
                        probs[off + a] = pr;
                        eb_v -= pr * lp;
                    } else {
                        logps[off + a] = 0.0f;
                        probs[off + a] = 0.0f;
                    }
                }
                br_ent[br] = eb_v;
                ent += eb_v;
                new_lp += logps[off + (uint)act_i[br]];
                off += bs;
            }

            const float log_ratio     = new_lp - old_logprobs[gr];
            const float ratio         = exp(clamp(log_ratio, -20.0f, 20.0f));
            const float approx_kl     = (ratio - 1.0f) - log_ratio;
            const float clipfrac      = (fabs(ratio - 1.0f) > clip_c) ? 1.0f : 0.0f;
            const float pg1           = -adv * ratio;
            const bool  pg_is_clipped = fabs(ratio - 1.0f) > clip_c;
            const float pg2           = -adv * clamp(ratio, 1.0f - clip_c, 1.0f + clip_c);
            const float pg_loss       = (pg_is_clipped && pg2 > pg1) ? pg2 : pg1;
            const float g_logp        = (pg_is_clipped && pg2 > pg1) ? 0.0f : (-adv * ratio);

            off = 0u;
            for (uint br = 0u; br < K_br; ++br) {
                const uint  bs     = pp.branch_sizes[br];
                const uint  chosen = (uint)act_i[br];
                const float eb_v   = br_ent[br];
                for (uint a = 0u; a < bs; ++a) {
                    if (legal_arr[off + a] != 0u) {
                        const float ind = (a == chosen) ? 1.0f : 0.0f;
                        const float dl  = g_logp * (ind - probs[off + a]) + ent_c * probs[off + a] * (logps[off + a] + eb_v);
                        dl_reg[off + a] = float(half(clamp(dl * gscale, -1024.0f, 1024.0f)));
                    }
                }
                off += bs;
            }

            acc_pg  += pg_loss;
            acc_ent += ent;
            acc_kl  += approx_kl;
            acc_cf  += clipfrac;
        }

        float4 dx0 = *(threadgroup const float4*)(sDX_f32 + sample_r * 36u + sub * 8u);
        float4 dx1 = *(threadgroup const float4*)(sDX_f32 + sample_r * 36u + sub * 8u + 4u);

        for (uint a = 0u; a < O; ++a) {
            const float dla = simd_shuffle(dl_reg[a], head_lane);
            dx0 += dla * sWa[a][sub * 2u + 0u];
            dx1 += dla * sWa[a][sub * 2u + 1u];
            float4 p0 = dla * x0;
            float4 p1 = dla * x1;
            p0 += simd_shuffle_xor(p0, 4u);  p1 += simd_shuffle_xor(p1, 4u);
            p0 += simd_shuffle_xor(p0, 8u);  p1 += simd_shuffle_xor(p1, 8u);
            p0 += simd_shuffle_xor(p0, 16u); p1 += simd_shuffle_xor(p1, 16u);
            if ((lane >> 2) == a) {
                dwa_acc0 += p0;
                dwa_acc1 += p1;
            }
            float dba = (sub == 0u) ? dla : 0.0f;
            dba = simd_sum(dba);
            if (lane == 0u) s_dba[sgid][a] += dba;
        }

        if (fp.do_silu != 0u && live) {
            device const half*  enc_u = act + fp.enc_u_off;
            device const float* b_enc = weights_f32 + fp.b_enc_off;
            const float4 u0 = float4(*(device const half4*)(enc_u + gr * 32u + sub * 8u)) + *(device const float4*)(b_enc + sub * 8u);
            const float4 u1 = float4(*(device const half4*)(enc_u + gr * 32u + sub * 8u + 4u)) + *(device const float4*)(b_enc + sub * 8u + 4u);
            const float4 s0 = 1.0f / (1.0f + exp(-u0));
            const float4 s1 = 1.0f / (1.0f + exp(-u1));
            dx0 = dx0 * s0 * (1.0f + u0 * (1.0f - s0));
            dx1 = dx1 * s1 * (1.0f + u1 * (1.0f - s1));
        }

        const size_t dyr = tile_dy ? tr : gr;
        if (tile_dy || live) {
            *(device half4*)(d_cur + dyr * 32u + sub * 8u)      = live ? half4(dx0) : half4(0.0h);
            *(device half4*)(d_cur + dyr * 32u + sub * 8u + 4u) = live ? half4(dx1) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce Actor dW (aliasing sArena4: 512 float4 = 8,192 B <= 9,216 B), Critic db, and PPO metrics!
    sArena4[(sgid * 32u + lane) * 2u + 0u] = dwa_acc0;
    sArena4[(sgid * 32u + lane) * 2u + 1u] = dwa_acc1;

    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        float2 bsum = dbc_pair[j];
        bsum += simd_shuffle_xor(bsum, 2u);
        bsum += simd_shuffle_xor(bsum, 4u);
        bsum += simd_shuffle_xor(bsum, 16u);
        if (fr_r == 0u) *(threadgroup float2*)(s_dbc[sgid] + (j * 8u + fr_c)) = bsum;
    }

    const float sg_pg  = simd_sum(acc_pg);
    const float sg_vf  = simd_sum(acc_vf);
    const float sg_ent = simd_sum(acc_ent);
    const float sg_kl  = simd_sum(acc_kl);
    const float sg_cf  = simd_sum(acc_cf);
    if (lane == 0u) {
        s_m_sg[0][sgid] = sg_pg;
        s_m_sg[1][sgid] = sg_vf;
        s_m_sg[2][sgid] = sg_ent;
        s_m_sg[3][sgid] = sg_kl;
        s_m_sg[4][sgid] = sg_cf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Partial layout per group (stride 1,328 floats):
    //   [0..255]:     dW_actor [8, 32]
    //   [256..263]:   db_actor [8]
    //   [264..1287]:  dW_critic [32, 32]
    //   [1288..1319]: db_critic [32]
    //   [1320..1324]: pg_loss, vf_loss, ent_loss, approx_kl, clipfrac
    device float* dst = dw_part + (size_t)tgid * 1328u;
    if (lid < 64u) {
        float4 sum4 = float4(0.0f);
        #pragma unroll
        for (uint sg = 0u; sg < 8u; ++sg) sum4 += sArena4[sg * 64u + lid];
        *(device float4*)(dst + lid * 4u) = sum4;
    }
    if (lid < O) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < 8u; ++sg) sum += s_dba[sg][lid];
        dst[256u + lid] = sum;
    }
    simdgroup_store(acc_dwc[0], dst + 264u + (dw_m + 0u) * 32u + dw_n, 32u);
    simdgroup_store(acc_dwc[1], dst + 264u + (dw_m + 8u) * 32u + dw_n, 32u);
    if (lid < 32u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < 8u; ++sg) sum += s_dbc[sg][lid];
        dst[1288u + lid] = sum;
    }
    if (lid < 5u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < 8u; ++sg) sum += s_m_sg[lid][sg];
        dst[1320u + lid] = sum;
    }
}

kernel void mingru_heads_ppo_finalize_hl(
    device const float*           dw_part [[buffer(0)]],
    device float*                 grads   [[buffer(1)]],
    device PpoMetricsBuf*         metrics [[buffer(2)]],
    constant FusedHeadsPpoParams& fp      [[buffer(3)]],
    constant PpoLossParams&       pp      [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]]
) {
    const uint  O     = pp.actor_out_dim;
    const uint  G     = fp.groups;
    const float sc    = fp.db_scale;
    const float inv_N = 1.0f / float(pp.N);

    for (uint e = lid; e < 1325u; e += 256u) {
        if (e < 256u && e >= O * 32u) continue;
        if (e >= 256u && e < 264u && (e - 256u) >= O) continue;
        float sum = 0.0f;
        for (uint g = 0u; g < G; ++g) sum += dw_part[(size_t)g * 1328u + e];
        if (e < 256u) {
            grads[fp.dw_act_off + e] = sum * sc;
        } else if (e < 264u) {
            grads[fp.db_act_off + (e - 256u)] = sum * sc;
        } else if (e < 1288u) {
            grads[fp.dw_crt_off + (e - 264u)] = sum * sc;
        } else if (e < 1320u) {
            grads[fp.db_crt_off + (e - 1288u)] = sum * sc;
        } else if (e == 1320u) {
            metrics->pg_loss = sum * inv_N;
        } else if (e == 1321u) {
            metrics->vf_loss = sum * inv_N;
        } else if (e == 1322u) {
            metrics->ent_loss = sum * inv_N;
        } else if (e == 1323u) {
            metrics->approx_kl = sum * inv_N;
        } else if (e == 1324u) {
            metrics->clipfrac = sum * inv_N;
        }
    }
}

// ============================================================================
// Split-K 32x128 8-Simdgroup Fused dW + db Kernel (10.5 KB SRAM -> 2-3 TGs/core on M4!)
// Eliminates the 4x redundant dY DRAM reads and 128-thread fallback of sgm_splitk_dw_db_f16 on H=32 encoders.
// ============================================================================
kernel void sgm_32x128_dw_db_f16(
    device const half*    dY      [[buffer(0)]],
    device const half*    X       [[buffer(1)]],
    device float*         dW_out  [[buffer(2)]],
    device float*         db_out  [[buffer(3)]],
    constant SgmDwParams& p       [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]]
) {
    const uint M = p.M, N = p.N, K = p.K, dy_s = p.dy_stride, sk = p.split_k;
    const uint m0   = tgid.y * 32u;
    const uint n0   = tgid.x * 128u;
    const uint s_id = tgid.z;
    if (m0 >= M || n0 >= N || s_id >= sk) return;

    const uint k_per       = ((K + sk - 1u) / sk + 31u) & ~31u;
    const uint k_start     = s_id * k_per;
    const uint k_end_slice = (k_start < K) ? min(K, k_start + k_per) : k_start;

    const uint sg_m = sgid >> 2;  // 0..1 -> 16 rows of M each
    const uint sg_n = sgid & 3u;  // 0..3 -> 32 cols of N each

    // 10,752 B (10.5 KB): sA[32, 36] half (2,304 B) + sB[32, 132] half (8,448 B); aliased by sEp[16, 132] float (8,448 B).
    threadgroup float4 sBuf4[672];
    threadgroup half*  sA  = (threadgroup half*)sBuf4;
    threadgroup half*  sB  = sA + 32u * 36u;
    threadgroup float* sEp = (threadgroup float*)sBuf4;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool do_db = (n0 == 0u && p.write_db != 0u);
    float4 db_acc = float4(0.0f);

    for (uint k0 = k_start; k0 < k_end_slice; k0 += 32u) {
        {
            const uint r_a  = lid >> 3;
            const uint c4_a = lid & 7u;
            const uint gk   = k0 + r_a;
            const uint gm   = m0 + c4_a * 4u;
            const half4 dy4 = (gk < k_end_slice && gm < M) ? *(device const half4*)(dY + (size_t)gk * dy_s + gm) : half4(0.0h);
            *(threadgroup half4*)(sA + r_a * 36u + c4_a * 4u) = dy4;
            if (do_db) db_acc += float4(dy4);
        }
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint idx  = lid + i * 256u;
            const uint r_b  = idx >> 5;
            const uint c4_b = idx & 31u;
            const uint gk   = k0 + r_b;
            const uint gn   = n0 + c4_b * 4u;
            *(threadgroup half4*)(sB + r_b * 132u + c4_b * 4u) =
                (gk < k_end_slice && gn < N) ? *(device const half4*)(X + (size_t)gk * N + gn) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_end = min(32u, k_end_slice - k0);
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            for (uint i = 0u; i < 2u; ++i)
                simdgroup_load(af[i], sA + kk * 36u + (sg_m * 16u + i * 8u), 36u, 0, true);
            for (uint j = 0u; j < 4u; ++j)
                simdgroup_load(bf[j], sB + kk * 132u + (sg_n * 32u + j * 8u), 132u, 0, false);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t w_base = (size_t)s_id * (size_t)M * (size_t)N;
    const float  sc     = (sk == 1u) ? p.scale : 1.0f;
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        if (sg_m == half_i) {
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], sEp + (i * 8u) * 132u + (sg_n * 32u + j * 8u), 132u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lid; idx < 512u; idx += 256u) {
            const uint r  = idx >> 5;
            const uint c4 = idx & 31u;
            const uint gm = m0 + half_i * 16u + r;
            const uint gn = n0 + c4 * 4u;
            if (gm < M && gn < N) {
                const float4 v = (*(threadgroup float4*)(sEp + r * 132u + c4 * 4u)) * sc;
                *(device float4*)(dW_out + w_base + (size_t)gm * N + gn) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (do_db) {
        const uint row = lid >> 3;
        const uint c4  = lid & 7u;
        *(threadgroup float4*)(sEp + row * 32u + c4 * 4u) = db_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 32u && m0 + lid < M) {
            float sum = 0.0f;
            for (uint r = 0u; r < 32u; ++r) sum += sEp[r * 32u + lid];
            db_out[(size_t)s_id * M + m0 + lid] = sum * sc;
        }
    }
}

// Direct-Gather 32x128 Encoder dW/db Kernel: reads X straight from rollout obs_src via perm[gk % MB],
// completely eliminating the 15.7 MB/iter t_obs DRAM writeback during mingru_fast_train_fwd!
kernel void sgm_32x128_dw_db_gather_f16(
    device const half*          dY      [[buffer(0)]],
    device const half*          X_src   [[buffer(1)]],
    device float*               dW_out  [[buffer(2)]],
    device float*               db_out  [[buffer(3)]],
    constant SgmDwGatherParams& p       [[buffer(4)]],
    device const uint*          perm    [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]]
) {
    const uint M = p.M, N = p.N, K = p.K, dy_s = p.dy_stride, sk = p.split_k, MB = p.MB;
    const uint m0   = tgid.y * 32u;
    const uint n0   = tgid.x * 128u;
    const uint s_id = tgid.z;
    if (m0 >= M || n0 >= N || s_id >= sk) return;

    const uint k_per       = ((K + sk - 1u) / sk + 31u) & ~31u;
    const uint k_start     = s_id * k_per;
    const uint k_end_slice = (k_start < K) ? min(K, k_start + k_per) : k_start;

    const uint sg_m = sgid >> 2;
    const uint sg_n = sgid & 3u;

    threadgroup float4 sBuf4[672];
    threadgroup half*  sA  = (threadgroup half*)sBuf4;
    threadgroup half*  sB  = sA + 32u * 36u;
    threadgroup float* sEp = (threadgroup float*)sBuf4;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool do_db  = (n0 == 0u && p.write_db != 0u);
    const bool contig = p.contiguous != 0u;
    float4 db_acc = float4(0.0f);

    for (uint k0 = k_start; k0 < k_end_slice; k0 += 32u) {
        {
            const uint r_a  = lid >> 3;
            const uint c4_a = lid & 7u;
            const uint gk   = k0 + r_a;
            const uint gm   = m0 + c4_a * 4u;
            const half4 dy4 = (gk < k_end_slice && gm < M) ? *(device const half4*)(dY + (size_t)gk * dy_s + gm) : half4(0.0h);
            *(threadgroup half4*)(sA + r_a * 36u + c4_a * 4u) = dy4;
            if (do_db) db_acc += float4(dy4);
        }
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint idx  = lid + i * 256u;
            const uint r_b  = idx >> 5;
            const uint c4_b = idx & 31u;
            const uint gk   = k0 + r_b;
            const uint gn   = n0 + c4_b * 4u;
            half4 xv = half4(0.0h);
            if (gk < k_end_slice && gn < N) {
                const uint t_row = gk / MB;
                const uint mb_i  = gk - t_row * MB;
                const uint src_b = contig ? mb_i : perm[mb_i];
                xv = *(device const half4*)(X_src + ((size_t)t_row * p.src_envs + src_b) * N + gn);
            }
            *(threadgroup half4*)(sB + r_b * 132u + c4_b * 4u) = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_end = min(32u, k_end_slice - k0);
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            for (uint i = 0u; i < 2u; ++i)
                simdgroup_load(af[i], sA + kk * 36u + (sg_m * 16u + i * 8u), 36u, 0, true);
            for (uint j = 0u; j < 4u; ++j)
                simdgroup_load(bf[j], sB + kk * 132u + (sg_n * 32u + j * 8u), 132u, 0, false);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t w_base = (size_t)s_id * (size_t)M * (size_t)N;
    const float  sc     = (sk == 1u) ? p.scale : 1.0f;
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        if (sg_m == half_i) {
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], sEp + (i * 8u) * 132u + (sg_n * 32u + j * 8u), 132u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lid; idx < 512u; idx += 256u) {
            const uint r  = idx >> 5;
            const uint c4 = idx & 31u;
            const uint gm = m0 + half_i * 16u + r;
            const uint gn = n0 + c4 * 4u;
            if (gm < M && gn < N) {
                const float4 v = (*(threadgroup float4*)(sEp + r * 132u + c4 * 4u)) * sc;
                *(device float4*)(dW_out + w_base + (size_t)gm * N + gn) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (do_db) {
        const uint row = lid >> 3;
        const uint c4  = lid & 7u;
        *(threadgroup float4*)(sEp + row * 32u + c4 * 4u) = db_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 32u && m0 + lid < M) {
            float sum = 0.0f;
            for (uint r = 0u; r < 32u; ++r) sum += sEp[r * 32u + lid];
            db_out[(size_t)s_id * M + m0 + lid] = sum * sc;
        }
    }
}

// Adds the CPU+SME2 co-trainer's unscaled gradient and metric sums (scaled by 1 / N_total) into grads_arena and metrics.
kernel void cpu_mingru_grad_add(
    device float*              grads   [[buffer(0)]],
    device const float*        cpu_row [[buffer(1)]],
    device PpoMetricsBuf*      metrics [[buffer(2)]],
    constant CpuGradAddParams& p       [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.padded_params) {
        grads[tid] += cpu_row[tid] * p.inv_n;
    } else if (tid == p.padded_params) {
        const uint m = p.padded_params;
        metrics->pg_loss   += cpu_row[m + 0u] * p.inv_n;
        metrics->vf_loss   += cpu_row[m + 1u] * p.inv_n;
        metrics->ent_loss  += cpu_row[m + 2u] * p.inv_n;
        metrics->approx_kl += cpu_row[m + 3u] * p.inv_n;
        metrics->clipfrac  += cpu_row[m + 4u] * p.inv_n;
    }
}

// Fuses cpu_mingru_grad_add + grad_norm_sq_p1 into ONE single pass over grads_arena (128 TGs x 256 threads).
kernel void cpu_mingru_grad_add_and_norm(
    device float*              grads        [[buffer(0)]],
    device const float*        cpu_row      [[buffer(1)]],
    device PpoMetricsBuf*      metrics      [[buffer(2)]],
    device float*              partial_norm [[buffer(3)]],
    constant CpuGradAddParams& p            [[buffer(4)]],
    uint gid        [[threadgroup_position_in_grid]],
    uint sgid       [[simdgroup_index_in_threadgroup]],
    uint lid        [[thread_position_in_threadgroup]],
    uint lane       [[thread_index_in_simdgroup]],
    uint num_groups [[threadgroups_per_grid]],
    uint tg_size    [[threads_per_threadgroup]]
) {
    threadgroup float s_sg[8];
    float sq_acc = 0.0f;
    const uint stride = num_groups * tg_size;
    for (uint i = gid * tg_size + lid; i < p.padded_params; i += stride) {
        const float g = grads[i] + cpu_row[i] * p.inv_n;
        grads[i] = g;
        sq_acc  += g * g;
    }
    if (gid == 0u && lid == 0u) {
        const uint m = p.padded_params;
        metrics->pg_loss   += cpu_row[m + 0u] * p.inv_n;
        metrics->vf_loss   += cpu_row[m + 1u] * p.inv_n;
        metrics->ent_loss  += cpu_row[m + 2u] * p.inv_n;
        metrics->approx_kl += cpu_row[m + 3u] * p.inv_n;
        metrics->clipfrac  += cpu_row[m + 4u] * p.inv_n;
    }
    const float sg_sq = simd_sum(sq_acc);
    if (lane == 0u) s_sg[sgid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float v   = (lane < (tg_size >> 5u)) ? s_sg[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) partial_norm[gid] = tot;
    }
}
