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
// Exact CPU FP64 Reference Forward + PPO Loss (for Central Finite Differences)
// ============================================================================
struct CpuFp64Net {
    uint32_t obs_dim, H, L, A, T, B, N;
    std::vector<double> W_enc, b_enc;
    std::vector<std::vector<double>> W_blk, b_blk;
    std::vector<double> W_actor, b_actor, W_critic, b_critic;

    std::vector<double> obs;       // [N, obs_dim]
    std::vector<double> h0_all;    // [L, B, H]
    std::vector<double> dones;     // [N]
    std::vector<int32_t> actions;  // [N]
    std::vector<double> old_lp;    // [N]
    std::vector<double> old_val;   // [N]
    std::vector<double> adv;       // [N]
    std::vector<double> ret;       // [N]
    double clip_coef, vf_coef, ent_coef;

    static inline double sigmoid_d(double x) {
        return 1.0 / (1.0 + std::exp(-x));
    }

    double forward_loss(std::vector<double>* out_logits = nullptr,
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

        // 3. Actor & Critic Heads + PPO Loss
        std::vector<double> logits(static_cast<size_t>(N) * A, 0.0);
        std::vector<double> values(N, 0.0);
        double total_loss = 0.0;

        for (uint32_t i = 0; i < N; ++i) {
            double max_l = -1e30;
            for (uint32_t a = 0; a < A; ++a) {
                double acc = b_actor[a];
                for (uint32_t h = 0; h < H; ++h) acc += x[i * H + h] * W_actor[a * H + h];
                logits[i * A + a] = acc;
                if (acc > max_l) max_l = acc;
            }
            double v_acc = b_critic[0];
            for (uint32_t h = 0; h < H; ++h) v_acc += x[i * H + h] * W_critic[h];
            values[i] = v_acc;

            double sum_e = 0.0;
            for (uint32_t a = 0; a < A; ++a) sum_e += std::exp(logits[i * A + a] - max_l);
            double lse = max_l + std::log(sum_e);

            double ent = 0.0;
            double new_lp = 0.0;
            for (uint32_t a = 0; a < A; ++a) {
                double lp = logits[i * A + a] - lse;
                double pr = std::exp(lp);
                ent -= pr * lp;
                if (static_cast<int32_t>(a) == actions[i]) new_lp = lp;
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

        if (out_logits) *out_logits = std::move(logits);
        if (out_values) *out_values = std::move(values);
        return total_loss / static_cast<double>(N);
    }
};

struct GradCheckRow {
    std::string name;
    size_t      count;
    double      max_abs;
    double      max_rel;
};

static GradCheckRow check_tensor_fd(
    const char* name,
    const float* gpu_grad,
    std::vector<double>& cpu_param,
    const CpuFp64Net& ref
) {
    const double eps = 1e-4;
    double max_abs = 0.0;
    double max_rel = 0.0;
    for (size_t i = 0; i < cpu_param.size(); ++i) {
        double orig = cpu_param[i];
        cpu_param[i] = orig + eps;
        double lp = ref.forward_loss();
        cpu_param[i] = orig - eps;
        double lm = ref.forward_loss();
        cpu_param[i] = orig;

        double num_g = (lp - lm) / (2.0 * eps);
        double gpu_g = static_cast<double>(gpu_grad[i]);
        double diff  = std::fabs(gpu_g - num_g);
        double denom = std::max({std::fabs(gpu_g), std::fabs(num_g), 1e-4});
        double rel   = diff / denom;
        if (diff > max_abs) max_abs = diff;
        if (rel  > max_rel) max_rel = rel;
    }
    return {name, cpu_param.size(), max_abs, max_rel};
}

} // namespace

// ============================================================================
// Gate 2: Numerical Gradient Verification (fp64 Central Finite Differences)
// ============================================================================
int run_grad_tests(const MetalCtx& ctx) {
    std::printf("\n====================================================================\n");
    std::printf("  METALPUFFER NUMERICAL GRADCHECK (Central FD eps=1e-4 in CPU fp64)\n");
    std::printf("  Architecture: Linear + SiLU + 2x(MinGRU T=16 w/ done resets + Highway) + PPO Loss\n");
    std::printf("====================================================================\n");

    const uint32_t obs_dim = 8u;
    const uint32_t H       = 16u;
    const uint32_t L       = 2u;
    const uint32_t A       = 4u;
    const uint32_t T       = 16u;
    const uint32_t B       = 4u;
    const uint32_t N       = T * B;

    PufferNet net;
    net.init(ctx, obs_dim, H, L, A, 0u, T, B, 2026ULL, true);

    // Auxiliary rollout buffers for PPO loss test
    Arena aux;
    Tensor t_act, t_old_lp, t_old_val, t_dones, t_adv, t_ret, t_partials, t_metrics;
    aux.reg(t_act,      {N}, sizeof(int32_t));
    aux.reg(t_old_lp,   {N});
    aux.reg(t_old_val,  {N});
    aux.reg(t_dones,    {N});
    aux.reg(t_adv,      {N});
    aux.reg(t_ret,      {N});
    aux.reg(t_partials, {128u * 5u});
    aux.reg_bytes(t_metrics, sizeof(PpoMetricsBuf));
    aux.finalize(ctx.device, "gradcheck_aux");

    // Populate inputs & mid-sequence done resets
    Pcg32 rng;
    pcg32_seed(&rng, 987654321ULL, 111ULL);
    auto rand_sym = [&]() -> float { return pcg32_uniform(&rng) * 2.0f - 1.0f; };

    for (size_t i = 0; i < net.t_obs.numel; ++i)    net.t_obs.host_ptr[i]    = rand_sym() * 0.8f;
    for (size_t i = 0; i < net.t_h0_all.numel; ++i) net.t_h0_all.host_ptr[i] = rand_sym() * 0.5f;

    // Make actor/critic weights non-tiny so all paths carry rich gradient signal
    for (size_t i = 0; i < net.W_actor.numel; ++i) net.W_actor.host_ptr[i] = rand_sym() * 0.4f;
    for (size_t i = 0; i < net.b_actor.numel; ++i) net.b_actor.host_ptr[i] = rand_sym() * 0.2f;
    for (size_t i = 0; i < net.b_critic.numel; ++i) net.b_critic.host_ptr[i] = rand_sym() * 0.2f;
    for (size_t i = 0; i < net.b_enc.numel; ++i) net.b_enc.host_ptr[i] = rand_sym() * 0.2f;
    for (uint32_t l = 0; l < L; ++l) {
        for (size_t i = 0; i < net.layers[l].b_blk.numel; ++i) net.layers[l].b_blk.host_ptr[i] = rand_sym() * 0.25f;
    }

    // Inject mid-sequence done=1 resets across sequences and timesteps
    for (uint32_t i = 0; i < N; ++i) t_dones.host_ptr[i] = 0.0f;
    t_dones.host_ptr[0u * B + 1u]  = 1.0f;
    t_dones.host_ptr[5u * B + 0u]  = 1.0f;
    t_dones.host_ptr[7u * B + 2u]  = 1.0f;
    t_dones.host_ptr[11u * B + 3u] = 1.0f;
    t_dones.host_ptr[15u * B + 1u] = 1.0f;

    for (uint32_t i = 0; i < N; ++i) {
        t_act.i32_ptr()[i] = static_cast<int32_t>(pcg32_bounded(&rng, A));
        t_adv.host_ptr[i]  = rand_sym() * 1.5f;
        t_ret.host_ptr[i]  = rand_sym() * 1.5f;
    }

    // Copy parameters to CPU fp64 reference and run 1 forward pass to set old_lp/old_val
    // well clear of non-differentiable clipping kinks (exercising BOTH clipped & unclipped branches)
    CpuFp64Net ref{};
    ref.obs_dim = obs_dim; ref.H = H; ref.L = L; ref.A = A; ref.T = T; ref.B = B; ref.N = N;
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
    ref.W_critic = copy_f32_to_f64(net.W_critic);
    ref.b_critic = copy_f32_to_f64(net.b_critic);
    ref.obs      = copy_f32_to_f64(net.t_obs);
    ref.h0_all   = copy_f32_to_f64(net.t_h0_all);
    ref.dones    = copy_f32_to_f64(t_dones);
    ref.actions.assign(t_act.i32_ptr(), t_act.i32_ptr() + N);
    ref.adv      = copy_f32_to_f64(t_adv);
    ref.ret      = copy_f32_to_f64(t_ret);
    ref.old_lp.assign(N, 0.0);
    ref.old_val.assign(N, 0.0);

    std::vector<double> init_logits, init_values;
    (void)ref.forward_loss(&init_logits, &init_values);

    // Choose old_lp / old_val with deliberate offsets (some inside clip zone, some strictly outside)
    for (uint32_t i = 0; i < N; ++i) {
        double max_l = -1e30;
        for (uint32_t a = 0; a < A; ++a) max_l = std::max(max_l, init_logits[i * A + a]);
        double se = 0.0;
        for (uint32_t a = 0; a < A; ++a) se += std::exp(init_logits[i * A + a] - max_l);
        double cur_lp = init_logits[i * A + static_cast<uint32_t>(ref.actions[i])] - (max_l + std::log(se));
        // Offset by +/-0.05 (inside clip) or +/-0.35 (outside clip, far from +/-0.182 boundary)
        double lp_off = ((i % 4u) == 0u) ? 0.35 : (((i % 4u) == 1u) ? -0.35 : 0.05);
        t_old_lp.host_ptr[i] = static_cast<float>(cur_lp - lp_off);
        ref.old_lp[i] = static_cast<double>(t_old_lp.host_ptr[i]);

        double v_off = ((i % 3u) == 0u) ? 0.35 : 0.05;
        t_old_val.host_ptr[i] = static_cast<float>(init_values[i] - v_off);
        ref.old_val[i] = static_cast<double>(t_old_val.host_ptr[i]);
    }

    // Set adv_mean=0, adv_inv_std=1 (normalize_adv = 0)
    PpoMetricsBuf* mb = t_metrics.ptr<PpoMetricsBuf>();
    mb->adv_mean = 0.0f;
    mb->adv_inv_std = 1.0f;

    // Run GPU forward + PPO loss + GPU backward
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        net.encode_train_forward(cmd, t_dones);
        {
            const PpoLossParams pp{N, A, 0.2f, 0.5f, 0.02f, 0u};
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
            [enc setBytes:&pp length:sizeof(pp) atIndex:11];
            dispatch_groups(enc, ctx.pso("ppo_loss_grad_p1"), 128u, 256u);

            [enc setBuffer:t_partials.buf offset:t_partials.offset_bytes atIndex:0];
            [enc setBuffer:t_metrics.buf  offset:t_metrics.offset_bytes  atIndex:1];
            [enc setBytes:&pp length:sizeof(pp) atIndex:2];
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
    std::printf("Forward Loss Parity: CPU fp64 = %.8f | GPU fp32 = %.8f | |diff| = %.3e\n\n",
                cpu_loss, gpu_loss, fwd_diff);

    // Check EVERY element of EVERY parameter tensor + h0 + obs
    std::vector<GradCheckRow> rows;
    rows.push_back(check_tensor_fd("W_enc",      net.dW_enc.host_ptr,             ref.W_enc,     ref));
    rows.push_back(check_tensor_fd("b_enc",      net.db_enc.host_ptr,             ref.b_enc,     ref));
    for (uint32_t l = 0; l < L; ++l) {
        char n1[32], n2[32];
        std::snprintf(n1, sizeof(n1), "L%u.W_blk(MG+HW)", l);
        std::snprintf(n2, sizeof(n2), "L%u.b_blk(MG+HW)", l);
        rows.push_back(check_tensor_fd(n1, net.d_layers[l].W_blk.host_ptr, ref.W_blk[l], ref));
        rows.push_back(check_tensor_fd(n2, net.d_layers[l].b_blk.host_ptr, ref.b_blk[l], ref));
    }
    rows.push_back(check_tensor_fd("W_actor",    net.dW_actor.host_ptr,           ref.W_actor,   ref));
    rows.push_back(check_tensor_fd("b_actor",    net.db_actor.host_ptr,           ref.b_actor,   ref));
    rows.push_back(check_tensor_fd("W_critic",   net.dW_critic.host_ptr,          ref.W_critic,  ref));
    rows.push_back(check_tensor_fd("b_critic",   net.db_critic.host_ptr,          ref.b_critic,  ref));
    rows.push_back(check_tensor_fd("d_h0 (T=16)",net.t_d_h0_all.host_ptr,         ref.h0_all,    ref));
    rows.push_back(check_tensor_fd("d_obs",      net.t_d_obs.host_ptr,            ref.obs,       ref));

    std::printf("%-16s %8s %14s %14s %8s\n", "Tensor", "Elems", "MaxAbsErr", "MaxRelErr", "Status");
    std::printf("--------------------------------------------------------------------\n");
    double worst_rel = 0.0;
    bool all_pass = (fwd_diff < 1e-4);
    for (const auto& r : rows) {
        bool ok = (r.max_rel < 1e-3);
        if (!ok) all_pass = false;
        worst_rel = std::max(worst_rel, r.max_rel);
        std::printf("%-16s %8zu %14.3e %14.3e %8s\n",
                    r.name.c_str(), r.count, r.max_abs, r.max_rel, ok ? "PASS" : "FAIL");
    }
    std::printf("--------------------------------------------------------------------\n");
    std::printf("Overall Gradcheck: %s (worst max_rel_err = %.3e, threshold < 1.000e-03)\n\n",
                all_pass ? "PASS" : "FAIL", worst_rel);
    return all_pass ? 0 : 1;
}

// ============================================================================
// Gate 3: CPU vs GPU Environment Parity (1,000 steps) + Raw Sim Throughput
// ============================================================================
static bool verify_env_parity(const MetalCtx& ctx, EnvType env_type) {
    const EnvSpec sp = get_env_spec(env_type);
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

    // Init GPU & CPU with identical seed
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        EnvKernelParams ep{N, sp.obs_dim, static_cast<uint32_t>(SEED & 0xFFFFFFFFu), static_cast<uint32_t>(SEED >> 32)};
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
            int32_t a = static_cast<int32_t>(pcg32_bounded(&act_rng, sp.num_actions));
            g_act.i32_ptr()[i] = a;
            c_act.i32_ptr()[i] = a;
        }

        // Step GPU
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            EnvKernelParams ep{N, sp.obs_dim, 0u, 0u};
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

        // Step CPU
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
                sp.name, max_obs_diff, max_rew_diff, max_done_diff, c_eps, g_eps, ok ? "PASS" : "FAIL");
    return ok;
}

static void bench_raw_env(const MetalCtx& ctx, EnvType env_type) {
    const EnvSpec sp = get_env_spec(env_type);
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
        for (uint32_t i = 0; i < N; ++i) act.i32_ptr()[i] = static_cast<int32_t>(pcg32_bounded(&rng, sp.num_actions));

        // 1. CPU GCD raw stepping benchmark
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

        // 2. GPU Metal raw stepping benchmark (all steps in 1 single command buffer!)
        @autoreleasepool {
            id<MTLCommandBuffer> initCmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [initCmd computeCommandEncoder];
            EnvKernelParams ep{N, sp.obs_dim, 42u, 0u};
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
            EnvKernelParams ep{N, sp.obs_dim, 0u, 0u};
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
                    sp.name, N, cpu_sps / 1e6, gpu_sps / 1e6, gpu_sps / cpu_sps);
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

int run_profile_bench(const MetalCtx& ctx) {
    // Micro-profile every GPU sub-stage for Breakout-sized workload: B=4096, T=32, MB=1024, N=32768, H=128, L=2
    const uint32_t B = 4096u, T = 32u, MB = 1024u, N = T * MB, H = 128u, L = 2u, obs_dim = 37u, A = 3u;
    PufferNet net;
    net.init(ctx, obs_dim, H, L, A, B, T, MB, 42ULL, false);

    Arena aux;
    Tensor dones, act, old_lp, old_val, adv, ret, partials, norm_p, metrics;
    aux.reg(dones,    {N});
    aux.reg(act,      {N}, sizeof(int32_t));
    aux.reg(old_lp,   {N});
    aux.reg(old_val,  {N});
    aux.reg(adv,      {N});
    aux.reg(ret,      {N});
    aux.reg(partials, {128u * 5u});
    aux.reg(norm_p,   {128u});
    aux.reg_bytes(metrics, sizeof(PpoMetricsBuf));
    aux.finalize(ctx.device, "prof_aux");
    metrics.ptr<PpoMetricsBuf>()->adv_inv_std = 1.0f;

    auto measure = [&](const char* label, int iters, auto&& encode_fn) {
        // Warmup
        @autoreleasepool {
            id<MTLCommandBuffer> c = [ctx.queue commandBuffer];
            encode_fn(c);
            [c commit];
            [c waitUntilCompleted];
        }
        double sum_ms = 0.0;
        for (int i = 0; i < iters; ++i) {
            @autoreleasepool {
                id<MTLCommandBuffer> c = [ctx.queue commandBuffer];
                encode_fn(c);
                [c commit];
                [c waitUntilCompleted];
                sum_ms += (c.GPUEndTime - c.GPUStartTime) * 1000.0;
            }
        }
        std::printf("  %-34s : %6.3f ms/call\n", label, sum_ms / iters);
    };

    std::printf("\n=== M4 GPU Per-Stage Micro-Profile (N=%u, MB=%u, T=%u, H=%u, L=%u) ===\n", N, MB, T, H, L);
    measure("Train Forward (total)", 10, [&](id<MTLCommandBuffer> c) { net.encode_train_forward(c, dones); });
    measure("  fwd: Enc GEMM [32768x37->128]", 10, [&](id<MTLCommandBuffer> c) {
        [net.gemm_t_enc_fwd encodeToCommandBuffer:c leftMatrix:net.m_t_obs rightMatrix:net.m_W_enc resultMatrix:net.m_t_enc_u];
    });
    measure("  fwd: bias_silu_fwd (2D)", 10, [&](id<MTLCommandBuffer> c) {
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        BiasActParams bp{N, H};
        [e setBuffer:net.t_enc_u.buf offset:net.t_enc_u.offset_bytes atIndex:0];
        [e setBuffer:net.b_enc.buf offset:net.b_enc.offset_bytes atIndex:1];
        [e setBuffer:net.t_layer_in[0].buf offset:net.t_layer_in[0].offset_bytes atIndex:2];
        [e setBytes:&bp length:sizeof(bp) atIndex:3];
        dispatch_2d(e, net.pso_bias_silu_fwd, H, N, 32u, 8u);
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
        dispatch_2d(e, net.pso_blk_scan_fwd, H, MB, 32u, 8u);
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
        dispatch_2d(e, net.pso_blk_scan_bwd, H, MB, 32u, 8u);
        [e endEncoding];
    });
    measure("  bwd: coalesced db (MB=1024,D=384)", 10, [&](id<MTLCommandBuffer> c) {
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        BiasActParams bp{MB, 3u * H};
        uint32_t gx = (3u * H + 31u) / 32u;
        [e setBuffer:net.t_db_seq.buf offset:net.t_db_seq.offset_bytes atIndex:0];
        [e setBuffer:net.t_db_partials.buf offset:net.t_db_partials.offset_bytes atIndex:1];
        [e setBytes:&bp length:sizeof(bp) atIndex:2];
        dispatch_groups_2d(e, net.pso_reduce_bias_p1, gx, 32u, 32u, 8u);
        [e setBuffer:net.t_db_partials.buf offset:net.t_db_partials.offset_bytes atIndex:0];
        [e setBuffer:net.d_layers[0].b_blk.buf offset:net.d_layers[0].b_blk.offset_bytes atIndex:1];
        [e setBytes:&bp length:sizeof(bp) atIndex:2];
        dispatch_1d(e, net.pso_reduce_bias_p2, 3u * H, 64u);
        [e endEncoding];
    });
    measure("  bwd: Blk dW GEMM [384x32768@128]", 10, [&](id<MTLCommandBuffer> c) {
        [net.gemm_t_blk_dW encodeToCommandBuffer:c leftMatrix:net.m_t_d_blk_proj rightMatrix:net.m_t_layer_in[0] resultMatrix:net.m_dW_blk[0]];
    });
    measure("  bwd: Blk dX GEMM [32768x384@128]", 10, [&](id<MTLCommandBuffer> c) {
        [net.gemm_t_blk_dX_acc encodeToCommandBuffer:c leftMatrix:net.m_t_d_blk_proj rightMatrix:net.m_W_blk[0] resultMatrix:net.m_t_d_prev];
    });
    measure("  bwd: PPO loss+grad+finalize", 10, [&](id<MTLCommandBuffer> c) {
        const PpoLossParams pp{N, A, 0.2f, 0.5f, 0.01f, 0u};
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        [e setBuffer:net.t_logits.buf offset:net.t_logits.offset_bytes atIndex:0];
        [e setBuffer:net.t_values.buf offset:net.t_values.offset_bytes atIndex:1];
        [e setBuffer:act.buf offset:act.offset_bytes atIndex:2];
        [e setBuffer:old_lp.buf offset:old_lp.offset_bytes atIndex:3];
        [e setBuffer:old_val.buf offset:old_val.offset_bytes atIndex:4];
        [e setBuffer:adv.buf offset:adv.offset_bytes atIndex:5];
        [e setBuffer:ret.buf offset:ret.offset_bytes atIndex:6];
        [e setBuffer:metrics.buf offset:metrics.offset_bytes atIndex:7];
        [e setBuffer:net.t_d_logits.buf offset:net.t_d_logits.offset_bytes atIndex:8];
        [e setBuffer:net.t_d_values.buf offset:net.t_d_values.offset_bytes atIndex:9];
        [e setBuffer:partials.buf offset:partials.offset_bytes atIndex:10];
        [e setBytes:&pp length:sizeof(pp) atIndex:11];
        dispatch_groups(e, ctx.pso("ppo_loss_grad_p1"), 128u, 256u);
        [e setBuffer:partials.buf offset:partials.offset_bytes atIndex:0];
        [e setBuffer:metrics.buf offset:metrics.offset_bytes atIndex:1];
        [e setBytes:&pp length:sizeof(pp) atIndex:2];
        dispatch_groups(e, ctx.pso("ppo_loss_metrics_finalize"), 1u, 128u);
        [e endEncoding];
    });
    measure("  opt: grad_norm + AdamW (single)", 10, [&](id<MTLCommandBuffer> c) {
        const AdamWParams ap{net.padded_param_count(), 128u, 3e-3f, 0.9f, 0.999f, 1e-5f, 0.0f, 0.5f, 10.0f, 1000.0f};
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        [e setBuffer:net.grads_arena.buf offset:0 atIndex:0];
        [e setBuffer:norm_p.buf offset:norm_p.offset_bytes atIndex:1];
        [e setBytes:&ap length:sizeof(ap) atIndex:2];
        dispatch_groups(e, ctx.pso("grad_norm_sq_p1"), 128u, 256u);
        [e setBuffer:net.weights_arena.buf offset:0 atIndex:0];
        [e setBuffer:net.grads_arena.buf offset:0 atIndex:1];
        [e setBuffer:net.opt_m_arena.buf offset:0 atIndex:2];
        [e setBuffer:net.opt_v_arena.buf offset:0 atIndex:3];
        [e setBuffer:norm_p.buf offset:norm_p.offset_bytes atIndex:4];
        [e setBuffer:metrics.buf offset:metrics.offset_bytes atIndex:5];
        [e setBytes:&ap length:sizeof(ap) atIndex:6];
        dispatch_1d(e, ctx.pso("adamw_fused_clip_step"), net.padded_param_count(), 256u);
        [e endEncoding];
    });
    std::printf("====================================================================\n\n");
    return 0;
}

} // namespace mp
