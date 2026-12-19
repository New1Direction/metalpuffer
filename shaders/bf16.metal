// Native Apple9 (M3/M4, Metal 3.1+) bfloat16 + hardware simdgroup_bfloat8x8 kernels (--bf16).
// Compiled into its own MTLLibrary (lib_bf16) with MTLLanguageVersion3_1 and fast math, leaving lib_nn/lib_fused untouched.
#include "common.h"
#include <metal_simdgroup_matrix>

static inline float2 bf_sigmoid2(float2 x) { return 1.0f / (1.0f + exp(-clamp(x, -80.0f, 80.0f))); }
static inline float2 bf_tanh2(float2 x)    { return tanh(clamp(x, -16.0f, 16.0f)); }
static inline float  bf_symexp(float x)    { return copysign(exp(min(fabs(x), 20.0f)) - 1.0f, x); }
static inline float  bf_symlog(float x)    { return copysign(log(1.0f + fabs(x)), x); }

static inline ushort bf_lane_of(uint row_in_frag, uint col_pair) {
    return (ushort)(((row_in_frag & 4u) << 2) | ((col_pair & 2u) << 2) | ((row_in_frag & 3u) << 1) | (col_pair & 1u));
}

static inline bfloat4 bf_load_obs4(
    device const half*  obs,
    device const float* rms_mean,
    device const float* rms_inv_std,
    uint gr, uint gc, uint B, uint obs_dim, uint K, uint use_obs_rms
) {
    if (gr >= B || gc >= K) return bfloat4(0.0bf);
    const half4 raw = *(device const half4*)(obs + (size_t)gr * K + gc);
    if (use_obs_rms == 0u) return bfloat4(float4(raw));
    const float4 v = float4(raw);
    float4 out = float4(0.0f);
    if (gc + 0u < obs_dim) out.x = clamp((v.x - rms_mean[gc + 0u]) * rms_inv_std[gc + 0u], -10.0f, 10.0f);
    if (gc + 1u < obs_dim) out.y = clamp((v.y - rms_mean[gc + 1u]) * rms_inv_std[gc + 1u], -10.0f, 10.0f);
    if (gc + 2u < obs_dim) out.z = clamp((v.z - rms_mean[gc + 2u]) * rms_inv_std[gc + 2u], -10.0f, 10.0f);
    if (gc + 3u < obs_dim) out.w = clamp((v.w - rms_mean[gc + 3u]) * rms_inv_std[gc + 3u], -10.0f, 10.0f);
    return bfloat4(out);
}

static inline void bf_sample_from_head_outputs(
    thread const float*    head_out,
    device const float*    log_std,
    device const uint8_t*  action_masks,
    device Pcg32*          rngs,
    device void*           actions_raw,
    device float*          logprobs,
    device float*          values,
    float                  val,
    uint                   b,
    constant SampleParams& p
) {
    const uint O = p.actor_out_dim;
    const uint K = p.action_branches;
    Pcg32 rng = rngs[b];
    float total_lp = 0.0f;

    if (mp_is_continuous(p.action_type)) {
        const bool squashed = (p.action_type == ACT_CONTINUOUS_TANH);
        device float* act_f = (device float*)actions_raw + b * K;
        const float half_log_2pi = 0.9189385332046727f;
        for (uint d = 0u; d < K; ++d) {
            const float mu  = head_out[d];
            const float ls  = clamp(log_std[d], -4.0f, 1.5f);
            const float std = exp(ls);
            float z = 0.0f;
            if (p.deterministic == 0u) {
                const float u1 = max(pcg32_uniform(&rng), 1e-7f);
                const float u2 = pcg32_uniform(&rng);
                z = sqrt(-2.0f * log(u1)) * cos(6.283185307179586f * u2);
            }
            const float raw_a = mu + std * z;
            float lp = -0.5f * z * z - ls - half_log_2pi;
            if (squashed) {
                const float ax = fabs(raw_a);
                const float log_det = 2.0f * (0.69314718056f - ax - log(1.0f + exp(-2.0f * ax)));
                lp -= log_det;
                act_f[d] = clamp(tanh(raw_a), -0.99991f, 0.99991f);
            } else {
                act_f[d] = raw_a;
            }
            total_lp += lp;
        }
    } else {
        device int32_t* act_i = (device int32_t*)actions_raw + b * K;
        uint off = 0u;
        for (uint br = 0u; br < K; ++br) {
            const uint bs = p.branch_sizes[br];
            bool any_legal = false;
            if (p.use_action_mask != 0u) {
                for (uint a = 0u; a < bs; ++a) {
                    if (action_masks[b * O + off + a] != 0u) { any_legal = true; break; }
                }
            }
            const bool apply_mask = (p.use_action_mask != 0u) && any_legal;
            float max_l = -1e30f;
            uint argmax = 0u;
            for (uint a = 0u; a < bs; ++a) {
                const bool legal = !apply_mask || (action_masks[b * O + off + a] != 0u);
                if (legal && head_out[off + a] > max_l) {
                    max_l  = head_out[off + a];
                    argmax = a;
                }
            }
            float sum_e = 0.0f;
            float probs[MAX_ACT_HEAD_DIM];
            for (uint a = 0u; a < bs; ++a) {
                const bool legal = !apply_mask || (action_masks[b * O + off + a] != 0u);
                const float ev = legal ? exp(head_out[off + a] - max_l) : 0.0f;
                probs[a] = ev;
                sum_e += ev;
            }
            const float lse = max_l + log(sum_e);
            uint chosen = argmax;
            if (p.deterministic == 0u) {
                const float inv_s = 1.0f / sum_e;
                const float u = pcg32_uniform(&rng);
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
    }
    rngs[b] = rng;
    logprobs[b] = total_lp;
    if (p.skip_value == 0u) values[b] = val;
}

static inline void bf_sample_discrete4(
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

kernel void cast_f32_to_bf16(
    device const float* src   [[buffer(0)]],
    device bfloat*      dst   [[buffer(1)]],
    constant uint32_t&  count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < count) dst[tid] = bfloat(src[tid]);
}

kernel void adamw_fused_clip_step_bf16(
    device float*         weights      [[buffer(0)]],
    device bfloat*        weights_bf16 [[buffer(1)]],
    device float*         grads        [[buffer(2)]],
    device float*         opt_m        [[buffer(3)]],
    device float*         opt_v        [[buffer(4)]],
    device const float*   partial_norm [[buffer(5)]],
    device PpoMetricsBuf* metrics      [[buffer(6)]],
    constant AdamWParams& p            [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float sdata[256];
    sdata[lid] = (lid < p.num_groups) ? partial_norm[lid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float grad_norm = sqrt(sdata[0]);
    if (gid == 0u && lid == 0u) metrics->grad_norm = grad_norm;
    const float clip = (grad_norm > p.max_grad_norm) ? (p.max_grad_norm / (grad_norm + 1e-6f)) : 1.0f;

    const uint idx = gid * 256u + lid;
    if (idx >= p.total_params) return;
    if (!isfinite(grad_norm)) {
        grads[idx] = 0.0f;
        return;
    }
    const float g = grads[idx] * clip;
    const float m = p.beta1 * opt_m[idx] + (1.0f - p.beta1) * g;
    const float v = p.beta2 * opt_v[idx] + (1.0f - p.beta2) * g * g;
    opt_m[idx] = m;
    opt_v[idx] = v;
    float w = weights[idx];
    w = w * (1.0f - p.lr * p.weight_decay) - p.lr * (m * p.bc1_inv) / (sqrt(v * p.bc2_inv) + p.eps);
    weights[idx]      = w;
    weights_bf16[idx] = bfloat(w);
    grads[idx]        = 0.0f;
}

// ============================================================================
// 1. Native Apple9 simdgroup_bfloat8x8 Fused MinGRU Rollout + Heads + Sampling
// ============================================================================
kernel void mingru_fused_rollout_sample_h32_bf16(
    device const half*          obs          [[buffer(0)]],
    device const bfloat*        weights_bf16 [[buffer(1)]],
    device const float*         weights_f32  [[buffer(2)]],
    device const float*         done         [[buffer(3)]],
    device const bfloat*        h_prev       [[buffer(4)]],
    device bfloat*              h_new        [[buffer(5)]],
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

    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint row  = sgid * 8u + fr_r;
    const uint b    = m0 + row;

    threadgroup float4  sBuf4[816];
    threadgroup bfloat* sX  = (threadgroup bfloat*)sBuf4;
    threadgroup bfloat* sW  = (threadgroup bfloat*)(sBuf4 + 288);

    simdgroup_float8x8 acc[12];

    // 1. Encoder via hardware simdgroup_bfloat8x8 MMA (double-wide k0 += 64 staging: 8 -> 4 barriers)
    {
        threadgroup bfloat* sEObs = sX;
        threadgroup bfloat* sEWe  = sX + 64u * 68u;
        for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const bfloat* W_enc = weights_bf16 + fp.w_enc_off;
        const uint K = fp.K;
        for (uint k0 = 0u; k0 < K; k0 += 64u) {
            #pragma unroll
            for (uint idx = lid; idx < 1024u; idx += 256u) {
                const uint r  = idx >> 4;
                const uint c4 = (idx & 15u) * 4u;
                const uint gc = k0 + c4;
                *(threadgroup bfloat4*)(sEObs + r * 68u + c4) =
                    bf_load_obs4(obs, rms_mean, rms_inv_std, m0 + r, gc, B, fp.obs_dim, K, fp.use_obs_rms);
            }
            #pragma unroll
            for (uint idx = lid; idx < 512u; idx += 256u) {
                const uint r  = idx >> 4;
                const uint c4 = (idx & 15u) * 4u;
                const uint gc = k0 + c4;
                *(threadgroup bfloat4*)(sEWe + r * 68u + c4) =
                    (gc < K) ? *(device const bfloat4*)(W_enc + (size_t)r * K + gc) : bfloat4(0.0bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_end = min(64u, K - k0);
            for (uint kk = 0u; kk < k_end; kk += 8u) {
                simdgroup_bfloat8x8 af, bf_m[4];
                simdgroup_load(af, sEObs + (sgid * 8u) * 68u + kk, 68u);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf_m[j], sEWe + (j * 8u) * 68u + kk, 68u, 0, true);
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[j], af, bf_m[j], acc[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device const float* b_enc = weights_f32 + fp.b_enc_off;
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c = j * 8u + fr_c;
            const float2 u = reinterpret_cast<thread float2&>(acc[j].thread_elements()) + float2(b_enc[c], b_enc[c + 1u]);
            *(threadgroup bfloat2*)(sX + row * 36u + c) = bfloat2(u * bf_sigmoid2(u));
        }
    }

    // 2. MinGRU + highway layers via hardware simdgroup_bfloat8x8 MMA
    const bool is_done = (b < B) && (done[b] != 0.0f);
    for (uint l = 0u; l < fp.num_layers; ++l) {
        for (uint j = 0u; j < 12u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const bfloat* W_blk = weights_bf16 + fp.w_blk_off[l];
        for (uint idx = lid; idx < 768u; idx += 256u) {
            *(threadgroup bfloat4*)(sW + (idx >> 3) * 36u + (idx & 7u) * 4u) =
                *(device const bfloat4*)(W_blk + (size_t)(idx >> 3) * 32u + (idx & 7u) * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_bfloat8x8 af;
            simdgroup_load(af, sX + (sgid * 8u) * 36u + kk, 36u);
            for (uint j = 0u; j < 12u; ++j) {
                simdgroup_bfloat8x8 bf_m;
                simdgroup_load(bf_m, sW + (j * 8u) * 36u + kk, 36u, 0, true);
                simdgroup_multiply_accumulate(acc[j], af, bf_m, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* b_blk = weights_f32 + fp.b_blk_off[l];
        const size_t h_base = (size_t)l * fp.h_layer_stride + (size_t)b * 32u;
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c  = j * 8u + fr_c;
            const float2 pz = float2(bfloat2(reinterpret_cast<thread float2&>(acc[j].thread_elements())));
            const float2 ph = float2(bfloat2(reinterpret_cast<thread float2&>(acc[4u + j].thread_elements())));
            const float2 pg = float2(bfloat2(reinterpret_cast<thread float2&>(acc[8u + j].thread_elements())));
            const float2 z       = bf_sigmoid2(pz + float2(b_blk[c], b_blk[c + 1u]));
            const float2 h_tilde = bf_tanh2(ph + float2(b_blk[32u + c], b_blk[33u + c]));
            const float2 g       = bf_sigmoid2(pg + float2(b_blk[64u + c], b_blk[65u + c]));
            float2 h_in = float2(0.0f);
            if (b < B && !is_done) h_in = float2(*(device const bfloat2*)(h_prev + h_base + c));
            const float2  h_val = (1.0f - z) * h_in + z * h_tilde;
            const float2  x_old = float2(*(threadgroup bfloat2*)(sX + row * 36u + c));
            const bfloat2 x_new = bfloat2(g * h_val + (1.0f - g) * x_old);
            *(threadgroup bfloat2*)(sX + row * 36u + c) = x_new;
            if (b < B) *(device bfloat2*)(h_new + h_base + c) = bfloat2(h_val);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Actor & Critic Heads + PCG32 Sample
    const float wc = float((weights_bf16 + fp.w_crt_off)[lane]);
    const float bc = weights_f32[fp.b_crt_off];
    const uint  eb = m0 + sgid * 8u + lane;

    if (fp.boot_only != 0u) {
        float my_val = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            const float xv = float(sX[(sgid * 8u + r) * 36u + lane]);
            const float sv = simd_sum(xv * wc) + bc;
            if (lane == r) my_val = sv;
        }
        if (lane < 8u && eb < B) {
            if (sp.use_symlog != 0u) my_val = bf_symexp(my_val);
            values[eb] = my_val;
        }
        return;
    }

    const uint O = sp.actor_out_dim;
    device const bfloat* W_act = weights_bf16 + fp.w_act_off;
    device const float*  b_act = weights_f32 + fp.b_act_off;

    if (O <= 4u && !mp_is_continuous(sp.action_type) && sp.action_branches == 1u && sp.use_action_mask == 0u) {
        const float wa0 = (0u < O) ? float(W_act[0u * 32u + lane]) : 0.0f;
        const float wa1 = (1u < O) ? float(W_act[1u * 32u + lane]) : 0.0f;
        const float wa2 = (2u < O) ? float(W_act[2u * 32u + lane]) : 0.0f;
        const float wa3 = (3u < O) ? float(W_act[3u * 32u + lane]) : 0.0f;
        const float ba0 = (0u < O) ? b_act[0u] : 0.0f;
        const float ba1 = (1u < O) ? b_act[1u] : 0.0f;
        const float ba2 = (2u < O) ? b_act[2u] : 0.0f;
        const float ba3 = (3u < O) ? b_act[3u] : 0.0f;

        float my_val = 0.0f, h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            const float xv = float(sX[(sgid * 8u + r) * 36u + lane]);
            const float sv = simd_sum(xv * wc) + bc;
            const float s0 = simd_sum(xv * wa0) + ba0;
            const float s1 = (1u < O) ? (simd_sum(xv * wa1) + ba1) : 0.0f;
            const float s2 = (2u < O) ? (simd_sum(xv * wa2) + ba2) : 0.0f;
            const float s3 = (3u < O) ? (simd_sum(xv * wa3) + ba3) : 0.0f;
            if (lane == r) {
                my_val = sv; h0 = s0; h1 = s1; h2 = s2; h3 = s3;
            }
        }
        if (lane < 8u && eb < B) {
            if (sp.use_symlog != 0u) my_val = bf_symexp(my_val);
            bf_sample_discrete4(h0, h1, h2, h3, my_val, eb, O, sp, rngs, (device int32_t*)actions, logprobs, values);
        }
        return;
    }

    float my_val = 0.0f;
    float head_out[MAX_ACT_HEAD_DIM];
    for (uint r = 0u; r < 8u; ++r) {
        const float xv = float(sX[(sgid * 8u + r) * 36u + lane]);
        const float sv = simd_sum(xv * wc) + bc;
        if (lane == r) my_val = sv;
    }
    for (uint a = 0u; a < O; ++a) {
        const float wa = float(W_act[a * 32u + lane]);
        const float ba = b_act[a];
        for (uint r = 0u; r < 8u; ++r) {
            const float xv = float(sX[(sgid * 8u + r) * 36u + lane]);
            const float sa = simd_sum(xv * wa) + ba;
            if (lane == r) head_out[a] = sa;
        }
    }
    if (lane < 8u && eb < B) {
        if (sp.use_symlog != 0u) my_val = bf_symexp(my_val);
        bf_sample_from_head_outputs(head_out, weights_f32 + fp.log_std_off, action_masks, rngs, actions, logprobs,
                                    values, my_val, eb, sp);
    }
}

// ============================================================================
// 2. Native Apple9 simdgroup_bfloat8x8 Parallel Affine Training Forward
// ============================================================================
kernel void mingru_fast_train_fwd_h32_bf16(
    device bfloat*              act          [[buffer(0)]],
    device const bfloat*        weights_bf16 [[buffer(1)]],
    device const float*         weights_f32  [[buffer(2)]],
    device const float*         dones        [[buffer(3)]],
    constant FusedTrainFwdParams& fp         [[buffer(4)]],
    device const half*          obs_src      [[buffer(5)]],
    device const uint32_t*      perm         [[buffer(6)]],
    device float*               values       [[buffer(7)]],
    device const float*         rewards      [[buffer(8)]],
    device float*               adv_out      [[buffer(9)]],
    device float*               ret_out      [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint MB  = fp.MB, T = fp.T, K = fp.K;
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
    const size_t tr  = (size_t)tgid * 64u + row;
    const bool tile_internal = fp.store_gates != 0u;

    const ushort prev1 = bf_lane_of(fr_r - min(fr_r, 1u), col_p);
    const ushort prev2 = bf_lane_of(fr_r - min(fr_r, 2u), col_p);
    const ushort prev4 = bf_lane_of(fr_r - min(fr_r, 4u), col_p);

    threadgroup float4  sBuf4[848];
    threadgroup bfloat* sX   = (threadgroup bfloat*)sBuf4;
    threadgroup bfloat* sW   = (threadgroup bfloat*)(sBuf4 + 288);
    threadgroup float4* sMap = sBuf4 + 720;

    simdgroup_float8x8 acc[12];

    // 1. Encoder (double-wide k0 += 64 staging: 8 -> 4 barriers)
    {
        threadgroup bfloat* sEObs = sX;
        threadgroup bfloat* sEWe  = sX + 64u * 68u;
        for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device half*         obs_h = (device half*)(act + fp.obs_off);
        device const bfloat* W_enc = weights_bf16 + fp.w_enc_off;
        const bool gather = fp.gather != 0u;

        bool   in_mb[4];
        size_t at[4], from[4];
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
                    v[i] = gather ? *(device const half4*)(obs_src + from[i] + gc) : *(device const half4*)(obs_h + at[i] + gc);
                }
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                if (gather && in_mb[i] && gc < K) *(device half4*)(obs_h + at[i] + gc) = v[i];
                *(threadgroup bfloat4*)(sEObs + ((lid >> 4) + i * 16u) * 68u + c4) = bfloat4(float4(v[i]));
            }
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const uint r = (lid >> 4) + i * 16u;
                *(threadgroup bfloat4*)(sEWe + r * 68u + c4) =
                    (gc < K) ? *(device const bfloat4*)(W_enc + (size_t)r * K + gc) : bfloat4(0.0bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_end = min(64u, K - k0);
            for (uint kk = 0u; kk < k_end; kk += 8u) {
                simdgroup_bfloat8x8 af, bf_m[4];
                simdgroup_load(af, sEObs + (sgid * 8u) * 68u + kk, 68u);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf_m[j], sEWe + (j * 8u) * 68u + kk, 68u, 0, true);
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[j], af, bf_m[j], acc[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device const float* b_enc = weights_f32 + fp.b_enc_off;
        device bfloat* enc_u = act + fp.enc_u_off;
        device bfloat* x0    = act + fp.x_off[0];
        const size_t   x0_r  = tile_internal ? tr : gr;
        for (uint j = 0u; j < 4u; ++j) {
            const uint    c   = j * 8u + fr_c;
            const float2  raw = reinterpret_cast<thread float2&>(acc[j].thread_elements());
            const float2  u   = raw + float2(b_enc[c], b_enc[c + 1u]);
            const bfloat2 x   = bfloat2(u * bf_sigmoid2(u));
            *(threadgroup bfloat2*)(sX + row * 36u + c) = x;
            if (live) *(device bfloat2*)(enc_u + gr * 32u + c) = bfloat2(raw);
            if (tile_internal || live) *(device bfloat2*)(x0 + x0_r * 32u + c) = live ? x : bfloat2(0.0bf);
        }
    }

    // 2. MinGRU + highway layers
    const bool is_done = live && (dones[gr] != 0.0f);
    for (uint l = 0u; l < fp.num_layers; ++l) {
        for (uint j = 0u; j < 12u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const bfloat* W_blk = weights_bf16 + fp.w_blk_off[l];
        for (uint idx = lid; idx < 768u; idx += 256u) {
            *(threadgroup bfloat4*)(sW + (idx >> 3) * 36u + (idx & 7u) * 4u) =
                *(device const bfloat4*)(W_blk + (size_t)(idx >> 3) * 32u + (idx & 7u) * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_bfloat8x8 af;
            simdgroup_load(af, sX + (sgid * 8u) * 36u + kk, 36u);
            for (uint j = 0u; j < 12u; ++j) {
                simdgroup_bfloat8x8 bf_m;
                simdgroup_load(bf_m, sW + (j * 8u) * 36u + kk, 36u, 0, true);
                simdgroup_multiply_accumulate(acc[j], af, bf_m, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float*  b_blk = weights_f32 + fp.b_blk_off[l];
        device bfloat*       proj  = act + fp.proj_off[l];
        device const bfloat* h0_l  = act + fp.h0_off[l];
        const size_t         ir    = tile_internal ? tr : gr;
        float2 A[4], B[4], g[4];

        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint    c       = j * 8u + fr_c;
            const bfloat2 pz      = bfloat2(reinterpret_cast<thread float2&>(acc[j].thread_elements()));
            const bfloat2 ph      = bfloat2(reinterpret_cast<thread float2&>(acc[4u + j].thread_elements()));
            const bfloat2 pg      = bfloat2(reinterpret_cast<thread float2&>(acc[8u + j].thread_elements()));
            const float2  z       = bf_sigmoid2(float2(pz) + float2(b_blk[c], b_blk[c + 1u]));
            const float2  h_tilde = bf_tanh2(float2(ph) + float2(b_blk[32u + c], b_blk[33u + c]));
            const float2  gv      = bf_sigmoid2(float2(pg) + float2(b_blk[64u + c], b_blk[65u + c]));
            g[j] = gv;
            if (tile_internal || live) {
                *(device bfloat2*)(proj + ir * 96u + c)       = tile_internal ? bfloat2(z)       : pz;
                *(device bfloat2*)(proj + ir * 96u + 32u + c) = tile_internal ? bfloat2(h_tilde) : ph;
                *(device bfloat2*)(proj + ir * 96u + 64u + c) = tile_internal ? bfloat2(gv)      : pg;
            }
            if (t == 0u) {
                const float2 h_init = (live && !is_done) ? float2(*(device const bfloat2*)(h0_l + (size_t)b * 32u + c))
                                                         : float2(0.0f);
                A[j] = float2(0.0f);
                B[j] = (1.0f - z) * h_init + z * h_tilde;
            } else {
                A[j] = is_done ? float2(0.0f) : (1.0f - z);
                B[j] = z * h_tilde;
            }
        }

        {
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
        }

        if (cps > 1u) {
            if (fr_r == 7u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) sMap[sgid * 16u + j * 4u + col_p] = float4(A[j], B[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device bfloat* mg    = act + fp.mg_off[l];
        device bfloat* x_out = act + fp.x_off[l + 1u];
        const bool     last  = (l + 1u == fp.num_layers);
        const bool     tile_xo = (!last && tile_internal) || (last && fp.tile_top_x != 0u);
        const size_t   xo_r  = tile_xo ? tr : gr;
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
            const float2  x_old = float2(*(threadgroup bfloat2*)(sX + row * 36u + c));
            const bfloat2 x_new = bfloat2(g[j] * h + (1.0f - g[j]) * x_old);
            *(threadgroup bfloat2*)(sX + row * 36u + c) = x_new;
            if (tile_internal || live) *(device bfloat2*)(mg + ir * 32u + c) = live ? bfloat2(h) : bfloat2(0.0bf);
            if (tile_xo || live) *(device bfloat2*)(x_out + xo_r * 32u + c) = live ? x_new : bfloat2(0.0bf);
        }
    }

    if (fp.do_critic != 0u) {
        device const bfloat* W_crt = weights_bf16 + fp.w_crt_off;
        device const float*  b_crt = weights_f32 + fp.b_crt_off;
        float v = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            v += dot(float2(*(threadgroup bfloat2*)(sX + row * 36u + c)), float2(*(device const bfloat2*)(W_crt + c)));
        }
        v += simd_shuffle_xor(v, 1u);
        v += simd_shuffle_xor(v, 8u);
        const float v_out = v + b_crt[0];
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
// 3. Native Apple9 simdgroup_bfloat8x8 Transcendental-Free MinGRU Layer Backward
// ============================================================================
kernel void mingru_fast_train_bwd_layer_h32_bf16(
    device bfloat*                    act          [[buffer(0)]],
    device const bfloat*              weights_bf16 [[buffer(1)]],
    device const float*               weights_f32  [[buffer(2)]],
    device const float*               dones        [[buffer(3)]],
    constant FusedTrainBwdFastParams& fp           [[buffer(4)]],
    device float*                     d_h0         [[buffer(5)]],
    device float*                     dw_part      [[buffer(6)]],
    device float*                     db_part      [[buffer(7)]],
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

    const ushort from1 = bf_lane_of(min(fr_r + 1u, 7u), col_p);
    const ushort from2 = bf_lane_of(min(fr_r + 2u, 7u), col_p);
    const ushort from4 = bf_lane_of(min(fr_r + 4u, 7u), col_p);

    threadgroup float4  sBuf4[992];
    threadgroup bfloat* sDP     = (threadgroup bfloat*)sBuf4;
    threadgroup float4* sMap    = sBuf4 + 800;
    threadgroup float*  sBiasSg = (threadgroup float*)(sBuf4 + 800);

    device const bfloat* dy_in = act + fp.dy_off;
    device const bfloat* x_in  = act + fp.x_off;
    device const bfloat* mg    = act + fp.mg_off;
    device const bfloat* proj  = act + fp.proj_off;
    device const bfloat* h0    = act + fp.h0_off;
    device const bfloat* enc_u = act + fp.enc_u_off;
    device bfloat*       out   = act + fp.out_off;
    device const bfloat* W_blk = weights_bf16 + fp.w_blk_off;
    device const float*  b_enc = weights_f32 + fp.b_enc_off;
    const bool dy_tm           = fp.dy_time_major != 0u;
    const bool to_enc          = fp.to_encoder != 0u;

    simdgroup_float8x8 acc_w[6];
    for (uint i = 0u; i < 6u; ++i) acc_w[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float b_acc = 0.0f;

    for (uint tile = tgid * fp.tiles_per_group; tile < (tgid + 1u) * fp.tiles_per_group; ++tile) {
        const uint b0 = tile * spt;
        if (b0 >= MB) break;
        const uint   b         = b0 + seq;
        const bool   live      = b < MB;
        const size_t gr        = (size_t)t * MB + b;
        const size_t tile_base = (size_t)tile * 64u;
        const size_t tr        = tile_base + row;
        const float  keep      = (live && dones[gr] != 0.0f) ? 0.0f : 1.0f;

        float2  dfx[4], dg_l[4], kz[4], kh[4], A[4], B[4];
        ushort2 skip_bits[4];

        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            float2 dy_t = float2(0.0f), x_t = float2(0.0f), fx_t = float2(0.0f), h_prev = float2(0.0f);
            float2 z = float2(0.0f), h_tilde = float2(0.0f), g = float2(0.0f);
            if (live) {
                dy_t    = float2(*(device const bfloat2*)(dy_in + (dy_tm ? gr : tr) * 32u + c));
                x_t     = float2(*(device const bfloat2*)(x_in + tr * 32u + c));
                fx_t    = float2(*(device const bfloat2*)(mg + tr * 32u + c));
                h_prev  = (t == 0u) ? float2(*(device const bfloat2*)(h0 + (size_t)b * 32u + c))
                                    : float2(*(device const bfloat2*)(mg + (tr - 1u) * 32u + c));
                z       = float2(*(device const bfloat2*)(proj + tr * 96u + c));
                h_tilde = float2(*(device const bfloat2*)(proj + tr * 96u + 32u + c));
                g       = float2(*(device const bfloat2*)(proj + tr * 96u + 64u + c));
            }
            dfx[j]            = dy_t * g;
            skip_bits[j]      = as_type<ushort2>(bfloat2(dy_t * (1.0f - g))) ^ ushort2(opaque_zero);
            const float2 dgl  = dy_t * (fx_t - x_t) * g * (1.0f - g);
            dg_l[j]           = dgl;
            const float2 h_in = h_prev * keep;
            A[j]              = (1.0f - z) * keep;
            B[j]              = A[j] * dfx[j];
            kz[j]             = (h_tilde - h_in) * z * (1.0f - z);
            kh[j]             = z * (1.0f - h_tilde * h_tilde);
            *(threadgroup bfloat2*)(sDP + row * 100u + 64u + c) = bfloat2(dgl);
        }

        {
            float2 af[4], bf_v[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from1); bf_v[j] = simd_shuffle(B[j], from1); }
            if (fr_r + 1u < 8u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf_v[j] + B[j]; A[j] = A[j] * af[j]; }
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from2); bf_v[j] = simd_shuffle(B[j], from2); }
            if (fr_r + 2u < 8u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf_v[j] + B[j]; A[j] = A[j] * af[j]; }
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from4); bf_v[j] = simd_shuffle(B[j], from4); }
            if (fr_r + 4u < 8u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf_v[j] + B[j]; A[j] = A[j] * af[j]; }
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
            *(threadgroup bfloat2*)(sDP + row * 100u + c)       = bfloat2(dzl);
            *(threadgroup bfloat2*)(sDP + row * 100u + 32u + c) = bfloat2(dhr);
            if (live && t == 0u) {
                const float4 m = sMap[sgid * 16u + j * 4u + col_p];
                *(device float2*)(d_h0 + (size_t)b * 32u + c) = m.xy * carry + m.zw;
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

        // dX & dW via native Apple9 simdgroup_bfloat8x8 MMA (stride-100 sDP eliminates 8-way transpose bank conflicts)
        simdgroup_float8x8 acc_x[4];
        for (uint j = 0u; j < 4u; ++j) acc_x[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 96u; kk += 8u) {
            simdgroup_bfloat8x8 af;
            simdgroup_load(af, sDP + (sgid * 8u) * 100u + kk, 100u);
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_bfloat8x8 bf_m;
                simdgroup_load(bf_m, W_blk + kk * 32u + j * 8u, 32u);
                simdgroup_multiply_accumulate(acc_x[j], af, bf_m, acc_x[j]);
            }
        }
        device const bfloat* x_tile = x_in + tile_base * 32u;
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_bfloat8x8 bf_m;
            simdgroup_load(bf_m, x_tile + kk * 32u + nb * 8u, 32u);
            for (uint i = 0u; i < 6u; ++i) {
                simdgroup_bfloat8x8 af;
                simdgroup_load(af, sDP + kk * 100u + (mh + i) * 8u, 100u, 0, true);
                simdgroup_multiply_accumulate(acc_w[i], af, bf_m, acc_w[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < 96u) {
            float s = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < 8u; ++sg) s += sBiasSg[sg * 96u + lid];
            b_acc += s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const size_t out_r = to_enc ? gr : tr;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            float2 v = reinterpret_cast<thread float2&>(acc_x[j].thread_elements()) + float2(as_type<bfloat2>(skip_bits[j]));
            if (to_enc) {
                if (live) {
                    const float2 u = float2(*(device const bfloat2*)(enc_u + gr * 32u + c)) + float2(b_enc[c], b_enc[c + 1u]);
                    const float2 s = bf_sigmoid2(u);
                    v = v * s * (1.0f + u * (1.0f - s));
                    *(device bfloat2*)(out + gr * 32u + c) = bfloat2(v);
                }
            } else {
                *(device bfloat2*)(out + out_r * 32u + c) = live ? bfloat2(v) : bfloat2(0.0bf);
            }
        }
    }

    device float* w_part = dw_part + (size_t)tgid * 3072u;
    for (uint i = 0u; i < 6u; ++i) simdgroup_store(acc_w[i], w_part + (mh + i) * 256u + nb * 8u, 32u);
    if (lid < 96u) db_part[(size_t)tgid * 96u + lid] = b_acc;
}

kernel void mingru_flash_bwd_all_h32_bf16(
    device bfloat*                     act          [[buffer(0)]],
    device const bfloat*               weights_bf16 [[buffer(1)]],
    device const float*                weights_f32  [[buffer(2)]],
    device const float*                dones        [[buffer(3)]],
    constant FusedFlashBwdAllParams&   fp           [[buffer(4)]],
    device float*                      d_h0_all     [[buffer(5)]],
    device float*                      dw_part_all  [[buffer(6)]],
    device float*                      db_part_all  [[buffer(7)]],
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

    const ushort from1 = bf_lane_of(min(fr_r + 1u, 7u), col_p);
    const ushort from2 = bf_lane_of(min(fr_r + 2u, 7u), col_p);
    const ushort from4 = bf_lane_of(min(fr_r + 4u, 7u), col_p);

    threadgroup float4  sBuf4[992];
    threadgroup bfloat* sDP     = (threadgroup bfloat*)sBuf4;
    threadgroup float4* sMap    = sBuf4 + 800;
    threadgroup float*  sBiasSg = (threadgroup float*)(sBuf4 + 800);

    device const bfloat* dy_in = act + fp.dy_off;
    device const bfloat* enc_u = act + fp.enc_u_off;
    device bfloat*       out   = act + fp.out_off;
    device const float*  b_enc = weights_f32 + fp.b_enc_off;
    const bool           dy_tm = fp.dy_time_major != 0u;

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
            dy_reg[j] = live ? float2(*(device const bfloat2*)(dy_in + (dy_tm ? gr : tr) * 32u + c)) : float2(0.0f);
        }

        for (int li = (int)L - 1; li >= 0; --li) {
            const uint l = (uint)li;
            device const bfloat* x_in  = act + fp.x_off[l];
            device const bfloat* mg    = act + fp.mg_off[l];
            device const bfloat* proj  = act + fp.proj_off[l];
            device const bfloat* h0    = act + fp.h0_off[l];
            device const bfloat* W_blk = weights_bf16 + fp.w_blk_off[l];

            float2  dfx[4], dg_l[4], kz[4], kh[4], A[4], B[4];
            ushort2 skip_bits[4];

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                const float2 dy_t = dy_reg[j];
                float2 x_t = float2(0.0f), fx_t = float2(0.0f), h_prev = float2(0.0f);
                float2 z = float2(0.0f), h_tilde = float2(0.0f), g = float2(0.0f);
                if (live) {
                    x_t     = float2(*(device const bfloat2*)(x_in + tr * 32u + c));
                    fx_t    = float2(*(device const bfloat2*)(mg + tr * 32u + c));
                    h_prev  = (t == 0u) ? float2(*(device const bfloat2*)(h0 + (size_t)b * 32u + c))
                                        : float2(*(device const bfloat2*)(mg + (tr - 1u) * 32u + c));
                    z       = float2(*(device const bfloat2*)(proj + tr * 96u + c));
                    h_tilde = float2(*(device const bfloat2*)(proj + tr * 96u + 32u + c));
                    g       = float2(*(device const bfloat2*)(proj + tr * 96u + 64u + c));
                }
                dfx[j]            = dy_t * g;
                skip_bits[j]      = as_type<ushort2>(bfloat2(dy_t * (1.0f - g))) ^ ushort2(opaque_zero);
                const float2 dgl  = dy_t * (fx_t - x_t) * g * (1.0f - g);
                dg_l[j]           = dgl;
                const float2 h_in = h_prev * keep;
                A[j]              = (1.0f - z) * keep;
                B[j]              = A[j] * dfx[j];
                kz[j]             = (h_tilde - h_in) * z * (1.0f - z);
                kh[j]             = z * (1.0f - h_tilde * h_tilde);
                *(threadgroup bfloat2*)(sDP + row * 100u + 64u + c) = bfloat2(dgl);
            }

            {
                float2 af[4], bf_v[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from1); bf_v[j] = simd_shuffle(B[j], from1); }
                if (fr_r + 1u < 8u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf_v[j] + B[j]; A[j] = A[j] * af[j]; }
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from2); bf_v[j] = simd_shuffle(B[j], from2); }
                if (fr_r + 2u < 8u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf_v[j] + B[j]; A[j] = A[j] * af[j]; }
                }
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { af[j] = simd_shuffle(A[j], from4); bf_v[j] = simd_shuffle(B[j], from4); }
                if (fr_r + 4u < 8u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) { B[j] = A[j] * bf_v[j] + B[j]; A[j] = A[j] * af[j]; }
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
                *(threadgroup bfloat2*)(sDP + row * 100u + c)       = bfloat2(dzl);
                *(threadgroup bfloat2*)(sDP + row * 100u + 32u + c) = bfloat2(dhr);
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
                simdgroup_bfloat8x8 af;
                simdgroup_load(af, sDP + (sgid * 8u) * 100u + kk, 100u);
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_bfloat8x8 bf_m;
                    simdgroup_load(bf_m, W_blk + kk * 32u + j * 8u, 32u);
                    simdgroup_multiply_accumulate(acc_x[j], af, bf_m, acc_x[j]);
                }
            }

            device float* w_part_l = dw_part_all + ((size_t)l * G + tgid) * 3072u;
            simdgroup_float8x8 acc_w[6];
            if (tile == t_start) {
                for (uint i = 0u; i < 6u; ++i) acc_w[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            } else {
                for (uint i = 0u; i < 6u; ++i) simdgroup_load(acc_w[i], w_part_l + (mh + i) * 256u + nb * 8u, 32u);
            }
            device const bfloat* x_tile = x_in + tile_base * 32u;
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_bfloat8x8 bf_m;
                simdgroup_load(bf_m, x_tile + kk * 32u + nb * 8u, 32u);
                for (uint i = 0u; i < 6u; ++i) {
                    simdgroup_bfloat8x8 af;
                    simdgroup_load(af, sDP + kk * 100u + (mh + i) * 8u, 100u, 0, true);
                    simdgroup_multiply_accumulate(acc_w[i], af, bf_m, acc_w[i]);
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
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = j * 8u + fr_c;
                float2 v = reinterpret_cast<thread float2&>(acc_x[j].thread_elements()) + float2(as_type<bfloat2>(skip_bits[j]));
                if (l > 0u) {
                    dy_reg[j] = live ? float2(bfloat2(v)) : float2(0.0f);
                } else if (live) {
                    const float2 u = float2(*(device const bfloat2*)(enc_u + gr * 32u + c)) + float2(b_enc[c], b_enc[c + 1u]);
                    const float2 s = bf_sigmoid2(u);
                    v = v * s * (1.0f + u * (1.0f - s));
                    *(device bfloat2*)(out + gr * 32u + c) = bfloat2(v);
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
// 4. Native bfloat16 Single-Pass Fused Actor Head + PPO Loss + Head Backward
// ============================================================================
kernel void mingru_heads_ppo_loss_bwd_h32_bf16(
    device bfloat*                  act          [[buffer(0)]],
    device const bfloat*            weights_bf16 [[buffer(1)]],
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

    threadgroup float4 sWa[8][8];
    threadgroup float  s_ba[8];
    threadgroup float4 s_dWa[8][8][8];
    threadgroup float  s_dba[8][8];
    threadgroup float  s_dwc[8][32];
    threadgroup float  s_m_sg[6][8];

    device const bfloat* W_act = weights_bf16 + fp.w_act_off;
    device const float*  b_act = weights_f32 + fp.b_act_off;
    device const bfloat* W_crt = weights_bf16 + fp.w_crt_off;
    device const bfloat* x_top = act + fp.x_top_off;
    device bfloat*       d_cur = act + fp.d_cur_off;

    if (lid < 64u) {
        const uint a  = lid >> 3;
        const uint c4 = lid & 7u;
        sWa[a][c4] = (a < O) ? float4(*(device const bfloat4*)(W_act + (size_t)a * 32u + c4 * 4u)) : float4(0.0f);
    }
    if (lid < 8u) s_ba[lid] = (lid < O) ? b_act[lid] : 0.0f;
    for (uint idx = lid; idx < 512u; idx += 256u) ((threadgroup float4*)s_dWa)[idx] = float4(0.0f);
    if (lid < 64u) ((threadgroup float*)s_dba)[lid] = 0.0f;

    const float4 wc0 = float4(*(device const bfloat4*)(W_crt + sub * 8u));
    const float4 wc1 = float4(*(device const bfloat4*)(W_crt + sub * 8u + 4u));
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
            x0 = float4(*(device const bfloat4*)(x_top + xr * 32u + sub * 8u));
            x1 = float4(*(device const bfloat4*)(x_top + xr * 32u + sub * 8u + 4u));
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
                        // bfloat has full 8-bit FP32 exponent range (~3.4e38): no [-1024, 1024] FP16 overflow clamp needed!
                        dl_reg[off + a] = float(bfloat(dl * gscale));
                    }
                }
                off += bs;
            }

            const float val              = values[gr];
            const float old_v            = (pp.use_symlog != 0u) ? bf_symlog(old_values[gr]) : old_values[gr];
            const float ret              = (pp.use_symlog != 0u) ? bf_symlog(returns[gr])    : returns[gr];
            const float v_diff           = val - ret;
            const float v_loss_unclipped = v_diff * v_diff;
            const float v_clip_c         = (pp.vf_clip_coef > 0.0f) ? pp.vf_clip_coef : clip_c;
            const bool  v_is_clipped     = fabs(val - old_v) > v_clip_c;
            const float v_clipped        = old_v + clamp(val - old_v, -v_clip_c, v_clip_c);
            const float v_diff_clipped   = v_clipped - ret;
            const float v_loss_clipped   = v_diff_clipped * v_diff_clipped;
            const float vf_loss = 0.5f * ((v_is_clipped && v_loss_clipped > v_loss_unclipped) ? v_loss_clipped : v_loss_unclipped);
            const float dv_raw  = (v_is_clipped && v_loss_clipped > v_loss_unclipped) ? 0.0f : (vf_c * v_diff);
            dv_f = float(bfloat(dv_raw * gscale));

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
            device const bfloat* enc_u = act + fp.enc_u_off;
            device const float*  b_enc = weights_f32 + fp.b_enc_off;
            const float4 u0 = float4(*(device const bfloat4*)(enc_u + gr * 32u + sub * 8u)) + *(device const float4*)(b_enc + sub * 8u);
            const float4 u1 = float4(*(device const bfloat4*)(enc_u + gr * 32u + sub * 8u + 4u)) + *(device const float4*)(b_enc + sub * 8u + 4u);
            const float4 s0 = 1.0f / (1.0f + exp(-clamp(u0, -80.0f, 80.0f)));
            const float4 s1 = 1.0f / (1.0f + exp(-clamp(u1, -80.0f, 80.0f)));
            dx0 = dx0 * s0 * (1.0f + u0 * (1.0f - s0));
            dx1 = dx1 * s1 * (1.0f + u1 * (1.0f - s1));
        }

        const size_t dyr = tile_dy ? tr : gr;
        if (tile_dy || live) {
            *(device bfloat4*)(d_cur + dyr * 32u + sub * 8u)      = live ? bfloat4(dx0) : bfloat4(0.0bf);
            *(device bfloat4*)(d_cur + dyr * 32u + sub * 8u + 4u) = live ? bfloat4(dx1) : bfloat4(0.0bf);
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

// ============================================================================
// 5. Native Apple9 simdgroup_bfloat8x8 Split-K 32x128 Fused dW_enc + db_enc
// ============================================================================
kernel void sgm_32x128_dw_db_bf16(
    device const bfloat*  dY      [[buffer(0)]],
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

    const uint sg_m = sgid >> 2;
    const uint sg_n = sgid & 3u;

    threadgroup float4  sBuf4[672];
    threadgroup bfloat* sA  = (threadgroup bfloat*)sBuf4;
    threadgroup bfloat* sB  = sA + 32u * 36u;
    threadgroup float*  sEp = (threadgroup float*)sBuf4;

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
            const bfloat4 dy4 = (gk < k_end_slice && gm < M) ? *(device const bfloat4*)(dY + (size_t)gk * dy_s + gm) : bfloat4(0.0bf);
            *(threadgroup bfloat4*)(sA + r_a * 36u + c4_a * 4u) = dy4;
            if (do_db) db_acc += float4(dy4);
        }
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint idx  = lid + i * 256u;
            const uint r_b  = idx >> 5;
            const uint c4_b = idx & 31u;
            const uint gk   = k0 + r_b;
            const uint gn   = n0 + c4_b * 4u;
            const half4 x4  = (gk < k_end_slice && gn < N) ? *(device const half4*)(X + (size_t)gk * N + gn) : half4(0.0h);
            *(threadgroup bfloat4*)(sB + r_b * 132u + c4_b * 4u) = bfloat4(float4(x4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_end = min(32u, k_end_slice - k0);
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_bfloat8x8 af[2], bf_m[4];
            for (uint i = 0u; i < 2u; ++i)
                simdgroup_load(af[i], sA + kk * 36u + (sg_m * 16u + i * 8u), 36u, 0, true);
            for (uint j = 0u; j < 4u; ++j)
                simdgroup_load(bf_m[j], sB + kk * 132u + (sg_n * 32u + j * 8u), 132u, 0, false);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf_m[j], acc[i][j]);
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
