#include "metal_ctx.hpp"
#include "../envs/squared.h"
#include "../envs/snake.h"
#include "../envs/breakout.h"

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

// ============================================================================
// Exact CPU FP64 Reference Forward + PPO Loss (Discrete / MultiDiscrete / Continuous)
// ============================================================================
struct CpuFp64Net {
    uint32_t   obs_dim, H, L, O, T, B, N;
    ActionSpec act_spec{};
    std::vector<double> W_enc, b_enc;
    std::vector<std::vector<double>> W_blk, b_blk;
    std::vector<double> W_actor, b_actor, log_std, W_critic, b_critic;

    std::vector<double>  obs;         // [N, obs_dim]
    std::vector<double>  h0_all;      // [L, B, H]
    std::vector<double>  dones;       // [N]
    std::vector<int32_t> actions_i32; // [N * K] for Discrete/MultiDiscrete
    std::vector<double>  actions_f64; // [N * D] for Continuous
    std::vector<double>  old_lp;      // [N]
    std::vector<double>  old_val;     // [N]
    std::vector<double>  adv;         // [N]
    std::vector<double>  ret;         // [N]
    double clip_coef, vf_coef, ent_coef;

    static inline double sigmoid_d(double x) {
        return 1.0 / (1.0 + std::exp(-x));
    }

    double forward_loss(std::vector<double>* out_head = nullptr,
                        std::vector<double>* out_values = nullptr) const {
        // 1. Encoder: obs @ W_enc^T + b_enc -> SiLU
        std::vector<double> x(static_cast<size_t>(N) * H, 0.0);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t h = 0; h < H; ++h) {
                double acc = b_enc[h];
                for (uint32_t d = 0; d < obs_dim; ++d) {
                    acc += obs[n * obs_dim + d] * W_enc[h * obs_dim + d];
                }
                double s = sigmoid_d(acc);
                x[n * H + h] = acc * s;
            }
        }

        // 2. L layers of fused [MinGRU + Highway]
        for (uint32_t l = 0; l < L; ++l) {
            std::vector<double> blk_proj(static_cast<size_t>(N) * 3u * H, 0.0);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t o = 0; o < 3u * H; ++o) {
                    double acc = b_blk[l][o];
                    for (uint32_t k = 0; k < H; ++k) {
                        acc += x[n * H + k] * W_blk[l][o * H + k];
                    }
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

        // 3. Actor & Critic Heads + Unified PPO Loss
        std::vector<double> head(static_cast<size_t>(N) * O, 0.0);
        std::vector<double> values(N, 0.0);
        double total_loss = 0.0;
        const double half_log_2pi = 0.5 * std::log(2.0 * M_PI);

        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t o = 0; o < O; ++o) {
                double acc = b_actor[o];
                for (uint32_t h = 0; h < H; ++h) acc += x[i * H + h] * W_actor[o * H + h];
                head[i * O + o] = acc;
            }
            double v_acc = b_critic[0];
            for (uint32_t h = 0; h < H; ++h) v_acc += x[i * H + h] * W_critic[h];
            values[i] = v_acc;

            double new_lp = 0.0;
            double ent    = 0.0;
            if (act_spec.action_type == ACT_CONTINUOUS) {
                uint32_t D = act_spec.action_branches;
                for (uint32_t d = 0; d < D; ++d) {
                    double mu = head[i * O + d];
                    double ls = std::clamp(log_std[d], -4.0, 1.5);
                    double inv_s = std::exp(-ls);
                    double u = (actions_f64[i * D + d] - mu) * inv_s;
                    new_lp += -0.5 * u * u - ls - half_log_2pi;
                    ent    += ls + 0.5 + half_log_2pi;
                }
            } else {
                uint32_t K = act_spec.action_branches;
                uint32_t off = 0;
                for (uint32_t br = 0; br < K; ++br) {
                    uint32_t bs = act_spec.branch_sizes[br];
                    double max_l = head[i * O + off];
                    for (uint32_t a = 1; a < bs; ++a) max_l = std::max(max_l, head[i * O + off + a]);
                    double sum_e = 0.0;
                    for (uint32_t a = 0; a < bs; ++a) sum_e += std::exp(head[i * O + off + a] - max_l);
                    double lse = max_l + std::log(sum_e);
                    int32_t chosen = actions_i32[i * K + br];
                    for (uint32_t a = 0; a < bs; ++a) {
                        double lp = head[i * O + off + a] - lse;
                        double pr = std::exp(lp);
                        ent -= pr * lp;
                        if (static_cast<int32_t>(a) == chosen) new_lp += lp;
                    }
                    off += bs;
                }
            }

            double log_ratio = std::clamp(new_lp - old_lp[i], -20.0, 20.0);
            double ratio = std::exp(log_ratio);
            double pg1 = -adv[i] * ratio;
            double pg2 = -adv[i] * std::clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef);
            double pg_loss = std::max(pg1, pg2);

            double vd = v_acc - ret[i];
            double vl1 = vd * vd;
            double vc = old_val[i] + std::clamp(v_acc - old_val[i], -clip_coef, clip_coef);
            double vdc = vc - ret[i];
            double vl2 = vdc * vdc;
            double vf_loss = 0.5 * std::max(vl1, vl2);

            total_loss += (pg_loss - ent_coef * ent + vf_coef * vf_loss);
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
    double grad_mul = 1.0
) {
    const double eps = 1e-4;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double diff_sq = 0.0;
    double ref_sq  = 0.0;
    for (size_t i = 0; i < cpu_param.size(); ++i) {
        double orig = cpu_param[i];
        cpu_param[i] = orig + eps;
        double lp = ref.forward_loss();
        cpu_param[i] = orig - eps;
        double lm = ref.forward_loss();
        cpu_param[i] = orig;

        double num_g = (lp - lm) / (2.0 * eps);
        double gpu_g = static_cast<double>(gpu_grad[i]) * grad_mul;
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

static bool run_single_gradcheck(const MetalCtx& ctx, const ActionSpec& act_spec, bool use_fp16, double rel_thresh) {
    std::printf("\n====================================================================\n");
    std::printf("  GRADCHECK [%s | %s] (Central FD eps=1e-4 in CPU fp64)\n",
                act_spec.describe().c_str(),
                use_fp16 ? "FP16 Mixed" : "FP32 Full");
    std::printf("====================================================================\n");

    const uint32_t obs_dim    = 8u;
    const uint32_t H          = 16u;
    const uint32_t L          = 2u;
    const uint32_t O          = act_spec.actor_out_dim;
    const uint32_t act_stride = act_spec.action_stride();
    const uint32_t T          = 16u;
    const uint32_t B          = 4u;
    const uint32_t N          = T * B;

    PufferNet net;
    net.init(ctx, obs_dim, H, L, act_spec, 0u, T, B, 2026ULL, use_fp16, !use_fp16);

    Arena aux;
    Tensor t_obs_f32, t_h0_f32, t_act, t_old_lp, t_old_val, t_dones, t_adv, t_ret, t_partials, t_metrics;
    aux.reg(t_obs_f32,  {N, obs_dim});
    aux.reg(t_h0_f32,   {L, B, H});
    aux.reg(t_act,      {N, act_stride}, sizeof(uint32_t));
    aux.reg(t_old_lp,   {N});
    aux.reg(t_old_val,  {N});
    aux.reg(t_dones,    {N});
    aux.reg(t_adv,      {N});
    aux.reg(t_ret,      {N});
    aux.reg(t_partials, {128u * 21u});
    aux.reg_bytes(t_metrics, sizeof(PpoMetricsBuf));
    aux.finalize(ctx.device, "gradcheck_aux");

    Pcg32 rng;
    pcg32_seed(&rng, 987654321ULL + act_spec.action_type * 1009ULL, 111ULL);
    auto rand_sym = [&]() -> float { return pcg32_uniform(&rng) * 2.0f - 1.0f; };

    for (size_t i = 0; i < t_obs_f32.numel; ++i) t_obs_f32.host_ptr[i] = rand_sym() * 0.8f;
    for (size_t i = 0; i < t_h0_f32.numel; ++i)  t_h0_f32.host_ptr[i]  = rand_sym() * 0.5f;

    for (size_t i = 0; i < net.W_actor.numel; ++i)  net.W_actor.host_ptr[i]  = rand_sym() * 0.4f;
    for (size_t i = 0; i < net.b_actor.numel; ++i)  net.b_actor.host_ptr[i]  = rand_sym() * 0.2f;
    for (size_t i = 0; i < net.b_critic.numel; ++i) net.b_critic.host_ptr[i] = rand_sym() * 0.2f;
    for (size_t i = 0; i < net.b_enc.numel; ++i)    net.b_enc.host_ptr[i]    = rand_sym() * 0.2f;
    if (act_spec.action_type == ACT_CONTINUOUS) {
        for (uint32_t d = 0; d < act_spec.action_branches; ++d) {
            net.log_std.host_ptr[d] = -0.3f + 0.4f * rand_sym();
        }
    }
    for (uint32_t l = 0; l < L; ++l) {
        for (size_t i = 0; i < net.layers[l].b_blk.numel; ++i) net.layers[l].b_blk.host_ptr[i] = rand_sym() * 0.25f;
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
        std::memcpy(net.t_h0_all.host_ptr, t_h0_f32.host_ptr, t_h0_f32.byte_size());
    }

    for (uint32_t i = 0; i < N; ++i) t_dones.host_ptr[i] = 0.0f;
    t_dones.host_ptr[0u * B + 1u]  = 1.0f;
    t_dones.host_ptr[5u * B + 0u]  = 1.0f;
    t_dones.host_ptr[7u * B + 2u]  = 1.0f;
    t_dones.host_ptr[11u * B + 3u] = 1.0f;
    t_dones.host_ptr[15u * B + 1u] = 1.0f;

    for (uint32_t i = 0; i < N; ++i) {
        if (act_spec.action_type == ACT_CONTINUOUS) {
            for (uint32_t d = 0; d < act_spec.action_branches; ++d) {
                t_act.host_ptr[i * act_stride + d] = rand_sym() * 0.9f;
            }
        } else {
            for (uint32_t br = 0; br < act_spec.action_branches; ++br) {
                t_act.i32_ptr()[i * act_stride + br] = static_cast<int32_t>(pcg32_bounded(&rng, act_spec.branch_sizes[br]));
            }
        }
        t_adv.host_ptr[i] = rand_sym() * 1.5f;
        t_ret.host_ptr[i] = rand_sym() * 1.5f;
    }

    CpuFp64Net ref{};
    ref.obs_dim = obs_dim; ref.H = H; ref.L = L; ref.O = O; ref.T = T; ref.B = B; ref.N = N;
    ref.act_spec = act_spec;
    ref.clip_coef = 0.2; ref.vf_coef = 0.5; ref.ent_coef = 0.02;

    auto copy_f32_to_f64 = [](const Tensor& t) {
        std::vector<double> v(t.numel);
        for (size_t i = 0; i < t.numel; ++i) v[i] = static_cast<double>(t.host_ptr[i]);
        return v;
    };
    ref.W_enc = copy_f32_to_f64(net.W_enc);
    ref.b_enc = copy_f32_to_f64(net.b_enc);
    ref.W_blk.resize(L); ref.b_blk.resize(L);
    for (uint32_t l = 0; l < L; ++l) {
        ref.W_blk[l] = copy_f32_to_f64(net.layers[l].W_blk);
        ref.b_blk[l] = copy_f32_to_f64(net.layers[l].b_blk);
    }
    ref.W_actor  = copy_f32_to_f64(net.W_actor);
    ref.b_actor  = copy_f32_to_f64(net.b_actor);
    ref.log_std  = copy_f32_to_f64(net.log_std);
    ref.W_critic = copy_f32_to_f64(net.W_critic);
    ref.b_critic = copy_f32_to_f64(net.b_critic);
    ref.obs      = copy_f32_to_f64(t_obs_f32);
    ref.h0_all   = copy_f32_to_f64(t_h0_f32);
    ref.dones    = copy_f32_to_f64(t_dones);
    if (act_spec.action_type == ACT_CONTINUOUS) {
        ref.actions_f64 = copy_f32_to_f64(t_act);
    } else {
        ref.actions_i32.assign(t_act.i32_ptr(), t_act.i32_ptr() + N * act_stride);
    }
    ref.adv = copy_f32_to_f64(t_adv);
    ref.ret = copy_f32_to_f64(t_ret);
    ref.old_lp.assign(N, 0.0);
    ref.old_val.assign(N, 0.0);

    std::vector<double> init_head, init_values;
    (void)ref.forward_loss(&init_head, &init_values);

    const double half_log_2pi = 0.5 * std::log(2.0 * M_PI);
    for (uint32_t i = 0; i < N; ++i) {
        double cur_lp = 0.0;
        if (act_spec.action_type == ACT_CONTINUOUS) {
            uint32_t D = act_spec.action_branches;
            for (uint32_t d = 0; d < D; ++d) {
                double ls = std::clamp(ref.log_std[d], -4.0, 1.5);
                double u = (ref.actions_f64[i * D + d] - init_head[i * O + d]) * std::exp(-ls);
                cur_lp += -0.5 * u * u - ls - half_log_2pi;
            }
        } else {
            uint32_t K = act_spec.action_branches;
            uint32_t off = 0;
            for (uint32_t br = 0; br < K; ++br) {
                uint32_t bs = act_spec.branch_sizes[br];
                double max_l = init_head[i * O + off];
                for (uint32_t a = 1; a < bs; ++a) max_l = std::max(max_l, init_head[i * O + off + a]);
                double se = 0.0;
                for (uint32_t a = 0; a < bs; ++a) se += std::exp(init_head[i * O + off + a] - max_l);
                cur_lp += init_head[i * O + off + static_cast<uint32_t>(ref.actions_i32[i * K + br])] - (max_l + std::log(se));
                off += bs;
            }
        }
        double lp_off = ((i % 4u) == 0u) ? 0.35 : (((i % 4u) == 1u) ? -0.35 : 0.05);
        t_old_lp.host_ptr[i] = static_cast<float>(cur_lp - lp_off);
        ref.old_lp[i] = static_cast<double>(t_old_lp.host_ptr[i]);

        double v_off = ((i % 3u) == 0u) ? 0.35 : 0.05;
        t_old_val.host_ptr[i] = static_cast<float>(init_values[i] - v_off);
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
            pp.clip_coef       = 0.2f;
            pp.vf_coef         = 0.5f;
            pp.ent_coef        = 0.02f;
            pp.grad_scale      = gs;
            for (uint32_t k = 0; k < MAX_ACT_BRANCHES; ++k) pp.branch_sizes[k] = act_spec.branch_sizes[k];

            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:net.t_logits.buf   offset:net.t_logits.offset_bytes   atIndex:0];
            [enc setBuffer:net.t_values.buf   offset:net.t_values.offset_bytes   atIndex:1];
            [enc setBuffer:t_act.buf          offset:t_act.offset_bytes          atIndex:2];
            [enc setBuffer:t_old_lp.buf       offset:t_old_lp.offset_bytes       atIndex:3];
            [enc setBuffer:t_old_val.buf      offset:t_old_val.offset_bytes      atIndex:4];
            [enc setBuffer:t_adv.buf          offset:t_adv.offset_bytes          atIndex:5];
            [enc setBuffer:t_ret.buf          offset:t_ret.offset_bytes          atIndex:6];
            [enc setBuffer:t_metrics.buf      offset:t_metrics.offset_bytes      atIndex:7];
            [enc setBuffer:net.t_d_logits.buf offset:net.t_d_logits.offset_bytes atIndex:8];
            [enc setBuffer:net.t_d_values.buf offset:net.t_d_values.offset_bytes atIndex:9];
            [enc setBuffer:t_partials.buf     offset:t_partials.offset_bytes     atIndex:10];
            [enc setBuffer:net.log_std.buf    offset:net.log_std.offset_bytes    atIndex:11];
            [enc setBytes:&pp length:sizeof(pp) atIndex:12];
            dispatch_groups(enc, ctx.pso(use_fp16 ? "ppo_loss_grad_p1_f16" : "ppo_loss_grad_p1"), 128u, 256u);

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
    double gpu_loss = static_cast<double>(mb->pg_loss) - 0.02 * static_cast<double>(mb->ent_loss)
                    + 0.5 * static_cast<double>(mb->vf_loss);
    double fwd_diff = std::fabs(cpu_loss - gpu_loss);
    std::printf("Forward Loss Parity: CPU fp64 = %.8f | GPU = %.8f | |diff| = %.3e\n",
                cpu_loss, gpu_loss, fwd_diff);

    std::vector<GradCheckRow> rows;
    rows.push_back(check_tensor_fd("W_enc",      net.dW_enc.host_ptr,    ref.W_enc,    ref));
    rows.push_back(check_tensor_fd("b_enc",      net.db_enc.host_ptr,    ref.b_enc,    ref));
    for (uint32_t l = 0; l < L; ++l) {
        char n1[32], n2[32];
        std::snprintf(n1, sizeof(n1), "L%u.W_blk(MG+HW)", l);
        std::snprintf(n2, sizeof(n2), "L%u.b_blk(MG+HW)", l);
        rows.push_back(check_tensor_fd(n1, net.d_layers[l].W_blk.host_ptr, ref.W_blk[l], ref));
        rows.push_back(check_tensor_fd(n2, net.d_layers[l].b_blk.host_ptr, ref.b_blk[l], ref));
    }
    rows.push_back(check_tensor_fd("W_actor",    net.dW_actor.host_ptr,  ref.W_actor,  ref));
    rows.push_back(check_tensor_fd("b_actor",    net.db_actor.host_ptr,  ref.b_actor,  ref));
    if (act_spec.action_type == ACT_CONTINUOUS) {
        rows.push_back(check_tensor_fd("log_std", net.d_log_std.host_ptr, ref.log_std, ref));
    }
    rows.push_back(check_tensor_fd("W_critic",   net.dW_critic.host_ptr, ref.W_critic, ref));
    rows.push_back(check_tensor_fd("b_critic",   net.db_critic.host_ptr, ref.b_critic, ref));
    rows.push_back(check_tensor_fd("d_h0 (T=16)",net.t_d_h0_all.host_ptr,ref.h0_all,   ref,
                                   use_fp16 ? (1.0 / static_cast<double>(N)) : 1.0));
    if (!use_fp16) {
        rows.push_back(check_tensor_fd("d_obs",  net.t_d_obs.host_ptr,   ref.obs,      ref));
    }

    std::printf("%-16s %8s %12s %12s %12s %8s\n", "Tensor", "Elems", "MaxAbsErr", "MaxRelErr", "RelL2Err", "Status");
    std::printf("------------------------------------------------------------------------\n");
    double worst_metric = 0.0;
    bool all_pass = (fwd_diff < (use_fp16 ? 1e-2 : 1e-4));
    for (const auto& r : rows) {
        double metric = use_fp16 ? r.rel_l2 : r.max_rel;
        bool ok = use_fp16 ? (r.rel_l2 < rel_thresh && r.max_abs < 5e-4) : (r.max_rel < rel_thresh);
        if (!ok) all_pass = false;
        worst_metric = std::max(worst_metric, metric);
        std::printf("%-16s %8zu %12.3e %12.3e %12.3e %8s\n",
                    r.name.c_str(), r.count, r.max_abs, r.max_rel, r.rel_l2, ok ? "PASS" : "FAIL");
    }
    std::printf("------------------------------------------------------------------------\n");
    std::printf("Result [%s | %s]: %s (worst %s = %.3e)\n",
                act_spec.describe().c_str(), use_fp16 ? "FP16" : "FP32",
                all_pass ? "PASS" : "FAIL",
                use_fp16 ? "rel_l2" : "max_rel", worst_metric);
    return all_pass;
}

} // namespace

// ============================================================================
// Gate 2: Numerical Gradient Verification across ALL Action Spaces (FP32 & FP16)
// ============================================================================
int run_grad_tests(const MetalCtx& ctx) {
    const uint32_t md_branches[3] = {5u, 2u, 3u};
    const ActionSpec specs[3] = {
        ActionSpec::discrete(4u),
        ActionSpec::multi_discrete(md_branches, 3u),
        ActionSpec::continuous(3u),
    };
    bool ok = true;
    for (const auto& sp : specs) {
        ok &= run_single_gradcheck(ctx, sp, false, 1e-3);
        ok &= run_single_gradcheck(ctx, sp, true,  5e-3);
    }
    std::printf("\n=== ALL GRADCHECKS (6/6): %s ===\n\n", ok ? "PASS" : "FAIL");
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
                           static_cast<uint32_t>(SEED & 0xFFFFFFFFu), static_cast<uint32_t>(SEED >> 32), 1u};
        [enc setBuffer:g_states.buf offset:g_states.offset_bytes atIndex:0];
        [enc setBuffer:g_obs.buf    offset:g_obs.offset_bytes    atIndex:1];
        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
        dispatch_1d(enc, pso_init, N);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    for (uint32_t i = 0; i < N; ++i) {
        if (env_type == EnvType::Squared) {
            squared_init_one(&c_states.ptr<SquaredState>()[i], c_obs.host_ptr + i * sp.obs_dim, SEED, i);
        } else if (env_type == EnvType::Snake) {
            snake_init_one(&c_states.ptr<SnakeState>()[i], c_obs.host_ptr + i * sp.obs_dim, SEED, i);
        } else {
            breakout_init_one(&c_states.ptr<BreakoutState>()[i], c_obs.host_ptr + i * sp.obs_dim, SEED, i);
        }
    }

    double max_obs_diff  = 0.0;
    double max_rew_diff  = 0.0;
    double max_done_diff = 0.0;
    for (size_t i = 0; i < g_obs.numel; ++i) {
        max_obs_diff = std::max(max_obs_diff, static_cast<double>(std::fabs(g_obs.host_ptr[i] - c_obs.host_ptr[i])));
    }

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
            EnvKernelParams ep{N, sp.obs_dim, (sp.obs_dim + 3u) & ~3u, 0u, 0u, 1u};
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
            if (env_type == EnvType::Squared) {
                squared_step_one(&c_states.ptr<SquaredState>()[i], c_act.i32_ptr()[i],
                                 c_obs.host_ptr + i * sp.obs_dim, &c_rew.host_ptr[i],
                                 &c_term.u8_ptr()[i], &c_trunc.u8_ptr()[i], &c_done.host_ptr[i],
                                 c_stats.ptr<EpisodeStatsBuf>());
            } else if (env_type == EnvType::Snake) {
                snake_step_one(&c_states.ptr<SnakeState>()[i], c_act.i32_ptr()[i],
                               c_obs.host_ptr + i * sp.obs_dim, &c_rew.host_ptr[i],
                               &c_term.u8_ptr()[i], &c_trunc.u8_ptr()[i], &c_done.host_ptr[i],
                               c_stats.ptr<EpisodeStatsBuf>());
            } else {
                breakout_step_one(&c_states.ptr<BreakoutState>()[i], c_act.i32_ptr()[i],
                                  c_obs.host_ptr + i * sp.obs_dim, &c_rew.host_ptr[i],
                                  &c_term.u8_ptr()[i], &c_trunc.u8_ptr()[i], &c_done.host_ptr[i],
                                  c_stats.ptr<EpisodeStatsBuf>());
            }
        }

        for (size_t i = 0; i < g_obs.numel; ++i) {
            max_obs_diff = std::max(max_obs_diff, static_cast<double>(std::fabs(g_obs.host_ptr[i] - c_obs.host_ptr[i])));
        }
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

static void bench_raw_env(const MetalCtx& ctx, EnvType env_type) {
    const EnvSpec sp = get_env_spec(env_type);
    const uint32_t A = sp.act_spec.actor_out_dim;
    const uint32_t counts[3] = {4096u, 16384u, 65536u};
    const uint32_t steps = 128u;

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
                                         &term.u8_ptr()[i], &trunc.u8_ptr()[i], &done.host_ptr[i],
                                         stats.ptr<EpisodeStatsBuf>());
                    else if (env_type == EnvType::Snake)
                        snake_step_one(&states.ptr<SnakeState>()[i], act.i32_ptr()[i],
                                       obs.host_ptr + static_cast<size_t>(i) * sp.obs_dim, &rew.host_ptr[i],
                                       &term.u8_ptr()[i], &trunc.u8_ptr()[i], &done.host_ptr[i],
                                       stats.ptr<EpisodeStatsBuf>());
                    else
                        breakout_step_one(&states.ptr<BreakoutState>()[i], act.i32_ptr()[i],
                                          obs.host_ptr + static_cast<size_t>(i) * sp.obs_dim, &rew.host_ptr[i],
                                          &term.u8_ptr()[i], &trunc.u8_ptr()[i], &done.host_ptr[i],
                                          stats.ptr<EpisodeStatsBuf>());
                }
            });
        }
        double cpu_sec = t_now_sec() - c0;
        double cpu_sps = (static_cast<double>(N) * steps) / cpu_sec;

        @autoreleasepool {
            id<MTLCommandBuffer> initCmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [initCmd computeCommandEncoder];
            EnvKernelParams ep{N, sp.obs_dim, (sp.obs_dim + 3u) & ~3u, 42u, 0u, 1u};
            [enc setBuffer:states.buf offset:states.offset_bytes atIndex:0];
            [enc setBuffer:obs.buf    offset:obs.offset_bytes    atIndex:1];
            [enc setBytes:&ep length:sizeof(ep) atIndex:2];
            dispatch_1d(enc, pso_init, N);
            [enc endEncoding];
            [initCmd commit];
            [initCmd waitUntilCompleted];
        }

        double g0 = t_now_sec();
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            EnvKernelParams ep{N, sp.obs_dim, (sp.obs_dim + 3u) & ~3u, 0u, 0u, 1u};
            [enc setBuffer:states.buf offset:states.offset_bytes atIndex:0];
            [enc setBuffer:act.buf    offset:act.offset_bytes    atIndex:1];
            [enc setBuffer:obs.buf    offset:obs.offset_bytes    atIndex:2];
            [enc setBuffer:rew.buf    offset:rew.offset_bytes    atIndex:3];
            [enc setBuffer:done.buf   offset:done.offset_bytes   atIndex:4];
            [enc setBuffer:stats.buf  offset:stats.offset_bytes  atIndex:5];
            [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            for (uint32_t st = 0; st < steps; ++st) {
                dispatch_1d(enc, pso_step, N);
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        double gpu_sec = t_now_sec() - g0;
        double gpu_sps = (static_cast<double>(N) * steps) / gpu_sec;

        std::printf("%-10s | envs=%6u | CPU GCD: %11.2f M SPS | GPU Metal: %11.2f M SPS | GPU/CPU: %5.2fx\n",
                    sp.name.c_str(), N, cpu_sps / 1e6, gpu_sps / 1e6, gpu_sps / cpu_sps);
    }
}

int run_env_tests(const MetalCtx& ctx) {
    std::printf("\n====================================================================\n");
    std::printf("  METALPUFFER CPU vs GPU ENV PARITY TEST (64 envs x 1,000 steps)\n");
    std::printf("====================================================================\n");
    bool ok = true;
    ok &= verify_env_parity(ctx, EnvType::Squared);
    ok &= verify_env_parity(ctx, EnvType::Snake);
    ok &= verify_env_parity(ctx, EnvType::Breakout);

    std::printf("\n====================================================================\n");
    std::printf("  RAW ENVIRONMENT STEPPING THROUGHPUT (CPU GCD vs GPU Metal)\n");
    std::printf("====================================================================\n");
    bench_raw_env(ctx, EnvType::Squared);
    bench_raw_env(ctx, EnvType::Snake);
    bench_raw_env(ctx, EnvType::Breakout);
    std::printf("====================================================================\n\n");
    return ok ? 0 : 1;
}

static void profile_mode(const MetalCtx& ctx, bool use_fp16) {
    const uint32_t B = 4096u, T = 32u, MB = 1024u, N = T * MB, H = 128u, L = 2u, obs_dim = 37u;
    PufferNet net;
    net.init(ctx, obs_dim, H, L, ActionSpec::discrete(3u), B, T, MB, 42ULL, use_fp16, false);

    Arena aux;
    Tensor dones, act, old_lp, old_val, adv, ret, partials, norm_p, metrics;
    aux.reg(dones,    {N});
    aux.reg(act,      {N}, sizeof(int32_t));
    aux.reg(old_lp,   {N});
    aux.reg(old_val,  {N});
    aux.reg(adv,      {N});
    aux.reg(ret,      {N});
    aux.reg(partials, {128u * 21u});
    aux.reg(norm_p,   {128u});
    aux.reg_bytes(metrics, sizeof(PpoMetricsBuf));
    aux.finalize(ctx.device, "prof_aux");
    metrics.ptr<PpoMetricsBuf>()->adv_inv_std = 1.0f;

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
            ms = ((c.GPUEndTime - c.GPUStartTime) * 1000.0) / iters;
        }
        std::printf("  %-36s : %6.3f ms/call\n", label, ms);
    };

    const uint32_t gw_silu = use_fp16 ? (H >> 2u) : H;
    const uint32_t gw_scan = use_fp16 ? (H >> 1u) : H;
    std::printf("\n=== M4 GPU Per-Stage Profile [%s] (N=%u, MB=%u, T=%u, H=%u, L=%u) ===\n",
                use_fp16 ? "FP16 Mixed" : "FP32 Full", N, MB, T, H, L);
    measure("Train Forward (total)", 10, [&](id<MTLCommandBuffer> c) { net.encode_train_forward(c, dones); });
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
    measure("Train Backward (total)", 10, [&](id<MTLCommandBuffer> c) { net.encode_train_backward(c, dones); });
    measure("  bwd: fused HW+MG scan (1L)", 10, [&](id<MTLCommandBuffer> c) {
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        MinGRUParams mp_p{T, MB, H};
        [e setBuffer:net.t_d_cur.buf offset:net.t_d_cur.offset_bytes atIndex:0];
        [e setBuffer:net.t_layer_in[0].buf offset:net.t_layer_in[0].offset_bytes atIndex:1];
        [e setBuffer:net.t_mg_out[0].buf offset:net.t_mg_out[0].offset_bytes atIndex:2];
        [e setBuffer:net.t_h0[0].buf offset:net.t_h0[0].offset_bytes atIndex:3];
        [e setBuffer:net.t_blk_proj[0].buf offset:net.t_blk_proj[0].offset_bytes atIndex:4];
        [e setBuffer:net.layers[0].b_blk.buf offset:net.layers[0].b_blk.offset_bytes atIndex:5];
        [e setBuffer:dones.buf offset:dones.offset_bytes atIndex:6];
        [e setBuffer:net.t_d_blk_proj.buf offset:net.t_d_blk_proj.offset_bytes atIndex:7];
        [e setBuffer:net.t_d_prev.buf offset:net.t_d_prev.offset_bytes atIndex:8];
        [e setBuffer:net.t_d_h0_all.buf offset:net.t_d_h0_all.offset_bytes atIndex:9];
        [e setBuffer:net.t_db_seq.buf offset:net.t_db_seq.offset_bytes atIndex:10];
        [e setBytes:&mp_p length:sizeof(mp_p) atIndex:11];
        dispatch_2d(e, net.pso_blk_scan_bwd, gw_scan, MB, 32u, 8u);
        [e endEncoding];
    });
    measure("  bwd: Blk dW GEMM [384x32768@128]", 10, [&](id<MTLCommandBuffer> c) {
        [net.gemm_t_blk_dW encodeToCommandBuffer:c leftMatrix:net.m_t_d_blk_proj rightMatrix:net.m_t_layer_in[0] resultMatrix:net.m_dW_blk[0]];
    });
    measure("  bwd: Blk dX GEMM [32768x384@128]", 10, [&](id<MTLCommandBuffer> c) {
        [net.gemm_t_blk_dX_acc encodeToCommandBuffer:c leftMatrix:net.m_t_d_blk_proj rightMatrix:net.m_W_blk[0] resultMatrix:net.m_t_d_prev];
    });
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
}

int run_profile_bench(const MetalCtx& ctx) {
    profile_mode(ctx, false);
    profile_mode(ctx, true);
    std::printf("====================================================================\n\n");
    return 0;
}

} // namespace mp
