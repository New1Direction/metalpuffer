#include "td3.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <vector>

namespace mp {

static inline double td3_now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

TrainResult run_td3_training(const MetalCtx& ctx, const EngineConfig& cfg) {
    TrainResult result{};
    if (cfg.env_metal_path.empty()) {
        std::fprintf(stderr, "[metalpuffer] ERROR: --algo td3 requires a continuous GPU Metal environment (--env-metal <path>)\n");
        return result;
    }

    GpuMetalPlugin gplug;
    if (!gplug.load(ctx, cfg.env_metal_path, true)) {
        return result;
    }
    const EnvSpec& espec = gplug.env_spec;
    if (!mp_is_continuous(espec.act_spec.action_type)) {
        std::fprintf(stderr, "[metalpuffer] ERROR: --algo td3 requires a continuous action space (env '%s' is %s)\n",
                     espec.name.c_str(), espec.act_spec.describe().c_str());
        return result;
    }

    const uint32_t K_agents    = std::max(1u, espec.agents_per_env);
    const uint32_t B           = std::max(K_agents, (cfg.num_envs / K_agents) * K_agents);
    const uint32_t obs_dim     = espec.obs_dim;
    const uint32_t obs_dim_pad = (obs_dim + 3u) & ~3u;
    const uint32_t act_dim     = espec.act_spec.action_branches;
    const uint32_t act_pad     = (act_dim + 3u) & ~3u;
    const uint32_t sa_pad      = (obs_dim + act_dim + 3u) & ~3u;
    const uint32_t H           = std::max(64u, (cfg.hidden_size + 3u) & ~3u);
    const uint32_t replay_cap  = std::max(B * 4u, cfg.replay_size);
    const uint32_t batch_size  = std::max(64u, (cfg.td3_batch_size + 63u) & ~63u);
    const uint32_t K_roll      = std::max(1u, cfg.bptt_horizon);
    const uint32_t U_per_iter  = std::max(1u, cfg.td3_updates_per_step * K_roll);
    const uint32_t pol_delay   = std::max(1u, cfg.td3_policy_delay);
    const uint32_t warmup_steps= std::max(B, cfg.td3_warmup_steps);
    const uint32_t steps_per_iter = B * K_roll;
    const uint32_t total_iters = static_cast<uint32_t>((cfg.total_steps + steps_per_iter - 1ULL) / steps_per_iter);
    bool           use_rms     = cfg.use_obs_rms;

    FastTd3Net net;
    net.init(ctx, obs_dim, act_dim, H, B, batch_size, cfg.seed, true);

    // Static GPU-Private Replay Buffer + Env State + Rollout Scratch (ZERO dynamic allocs in hot loop!)
    Arena rb_arena, io_arena;
    Tensor rb_obs, rb_nobs, rb_act, rb_rew, rb_done;
    Tensor env_states, policy_rngs, obs_buf[2], obs_norm_buf, actions_buf, rew_buf, done_buf, masks_dummy, cobs_dummy;
    Tensor b_obs, b_nobs, b_sa, b_rew, b_done;
    Tensor stats_tensor, rms_count, rms_mean, rms_m2, rms_inv_std;

    rb_arena.reg(rb_obs,       {replay_cap, obs_dim_pad}, sizeof(uint16_t));
    rb_arena.reg(rb_nobs,      {replay_cap, obs_dim_pad}, sizeof(uint16_t));
    rb_arena.reg(rb_act,       {replay_cap, act_dim},     sizeof(float));
    rb_arena.reg(rb_rew,       {replay_cap},              sizeof(float));
    rb_arena.reg(rb_done,      {replay_cap},              sizeof(float));
    rb_arena.reg_bytes(env_states,  static_cast<size_t>(B) * espec.state_bytes);
    rb_arena.reg_bytes(policy_rngs, static_cast<size_t>(B) * sizeof(Pcg32));
    rb_arena.reg(obs_buf[0],   {B, obs_dim_pad}, sizeof(uint16_t));
    rb_arena.reg(obs_buf[1],   {B, obs_dim_pad}, sizeof(uint16_t));
    rb_arena.reg(obs_norm_buf, {B, obs_dim_pad}, sizeof(uint16_t));
    rb_arena.reg(actions_buf,  {B, act_dim},     sizeof(float));
    rb_arena.reg(rew_buf,      {B},              sizeof(float));
    rb_arena.reg(done_buf,     {B},              sizeof(float));
    rb_arena.reg(masks_dummy,  {B, act_dim},     sizeof(uint8_t));
    rb_arena.reg(cobs_dummy,   {16u},            sizeof(uint16_t));
    rb_arena.reg(b_obs,        {batch_size, obs_dim_pad}, sizeof(uint16_t));
    rb_arena.reg(b_nobs,       {batch_size, obs_dim_pad}, sizeof(uint16_t));
    rb_arena.reg(b_sa,         {batch_size, sa_pad},      sizeof(uint16_t));
    rb_arena.reg(b_rew,        {batch_size},              sizeof(float));
    rb_arena.reg(b_done,       {batch_size},              sizeof(float));
    rb_arena.finalize(ctx.device, "td3_replay_gpu", true);

    io_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf));
    io_arena.reg(rms_count,   {obs_dim});
    io_arena.reg(rms_mean,    {obs_dim});
    io_arena.reg(rms_m2,      {obs_dim});
    io_arena.reg(rms_inv_std, {obs_dim});
    io_arena.finalize(ctx.device, "td3_io", false);

    stats_tensor.ptr<EpisodeStatsBuf>()->num_metrics = espec.num_custom_metrics;
    for (uint32_t d = 0; d < obs_dim; ++d) {
        rms_count.host_ptr[d]   = 0.0f;
        rms_mean.host_ptr[d]    = 0.0f;
        rms_m2.host_ptr[d]      = 0.0f;
        rms_inv_std.host_ptr[d] = 1.0f;
    }

    if (!cfg.load_path.empty()) {
        if (!net.load_actor_from_checkpoint(ctx, cfg.load_path, use_rms, rms_count, rms_mean, rms_m2, rms_inv_std)) {
            return result;
        }
        if (!cfg.quiet) {
            std::printf("[metalpuffer] Loaded FastTD3 actor checkpoint '%s' (obs_rms=%s)\n",
                        cfg.load_path.c_str(), use_rms ? "on" : "off");
        }
    }

    // Pre-allocate lightweight actor export net ONCE outside hot loop (zero hot-loop allocs!)
    const bool need_save_net = !cfg.save_path.empty() || !cfg.save_best_path.empty() || !cfg.export_infer_path.empty();
    PufferNet save_net;
    if (need_save_net) {
        save_net.init(ctx, obs_dim, H, 1u, ActionSpec::continuous(act_dim, true),
                      0u, 0u, 0u, 0ULL, false, false, ConvSpec{}, false, 0u, ARCH_MLP, false);
    }

    FILE* log_fp = nullptr;
    if (!cfg.log_path.empty()) {
        log_fp = std::fopen(cfg.log_path.c_str(), "wb");
        if (!log_fp) {
            std::fprintf(stderr, "[metalpuffer] WARNING: cannot open --log '%s'\n", cfg.log_path.c_str());
        }
    }

    id<MTLComputePipelineState> pso_rng_init     = ctx.pso("policy_rng_init");
    id<MTLComputePipelineState> pso_norm_obs_f16 = ctx.pso("norm_obs_f16_to_f16");
    id<MTLComputePipelineState> pso_obs_rms_f16  = ctx.pso("obs_rms_update_f16");
    id<MTLComputePipelineState> pso_explore      = ctx.pso("td3_actor_explore_f16");
    id<MTLComputePipelineState> pso_push         = ctx.pso("td3_replay_push_f16");
    id<MTLComputePipelineState> pso_sample       = ctx.pso("td3_replay_sample_f16");

    // Initialize RNGs and GPU Envs
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        rb_arena.clear_gpu(cmd);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        SampleParams sp{};
        sp.B = B; sp.H = H; sp.actor_out_dim = act_dim;
        sp.step_seed_lo = static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFu);
        sp.step_seed_hi = static_cast<uint32_t>(cfg.seed >> 32);
        [enc setBuffer:policy_rngs.buf offset:policy_rngs.offset_bytes atIndex:0];
        [enc setBytes:&sp length:sizeof(sp) atIndex:1];
        dispatch_1d(enc, pso_rng_init, B);

        EnvKernelParams ep{B, obs_dim, obs_dim_pad,
                           static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFu),
                           static_cast<uint32_t>(cfg.seed >> 32),
                           act_dim, act_dim, std::clamp(cfg.difficulty, 0.0f, 1.0f), 0u, 0u, 0u, 0u};
        [enc setBuffer:env_states.buf  offset:env_states.offset_bytes  atIndex:0];
        [enc setBuffer:obs_buf[0].buf  offset:obs_buf[0].offset_bytes  atIndex:1];
        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
        [enc setBuffer:masks_dummy.buf offset:masks_dummy.offset_bytes atIndex:3];
        [enc setBuffer:cobs_dummy.buf  offset:cobs_dummy.offset_bytes  atIndex:4];
        dispatch_1d(enc, gplug.pso_init, (K_agents > 1u) ? (B / K_agents) : B);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    if (!cfg.quiet) {
        double rb_mb = static_cast<double>(rb_arena.total_bytes) / (1024.0 * 1024.0);
        std::printf("[metalpuffer] FastTD3 '%s': H=%u | obs=%u | action=%s | envs=%u x %u | replay=%u (%.1f MB) | batch=%u | upd/iter=%u | obs_rms=%s\n",
                    espec.name.c_str(), H, obs_dim, espec.act_spec.describe().c_str(),
                    B, K_roll, replay_cap, rb_mb, batch_size, U_per_iter, use_rms ? "on" : "off");
        std::fflush(stdout);
    }

    // Episode Telemetry Ring
    static constexpr size_t EP_WINDOW = 512;
    const uint32_t num_cm = espec.num_custom_metrics;
    float ep_ret_ring[EP_WINDOW] = {}, ep_len_ring[EP_WINDOW] = {};
    float cm_ring[MAX_CUSTOM_METRICS][EP_WINDOW] = {};
    size_t ep_ring_count = 0, ep_ring_head = 0;
    double ep_ret_sum = 0.0, ep_len_sum = 0.0;
    double cm_sum[MAX_CUSTOM_METRICS] = {};
    uint32_t last_stats_idx = 0;
    float peak_return = -1e30f;
    float best_saved_return = -1e30f;
    bool  saved_best_any = false;

    auto drain_stats = [&]() {
        EpisodeStatsBuf* sb = stats_tensor.ptr<EpisodeStatsBuf>();
        uint32_t cur = __atomic_load_n(&sb->write_idx, __ATOMIC_RELAXED);
        uint32_t delta = cur - last_stats_idx;
        if (delta == 0u) return;
        uint32_t to_read = (delta > STATS_RING_SIZE) ? STATS_RING_SIZE : delta;
        uint32_t start_idx = cur - to_read;
        for (uint32_t k = 0; k < to_read; ++k) {
            uint32_t slot = (start_idx + k) & STATS_RING_MASK;
            float r = sb->returns[slot];
            float l = sb->lengths[slot];
            if (ep_ring_count == EP_WINDOW) {
                ep_ret_sum -= ep_ret_ring[ep_ring_head];
                ep_len_sum -= ep_len_ring[ep_ring_head];
                for (uint32_t c = 0; c < num_cm; ++c) cm_sum[c] -= cm_ring[c][ep_ring_head];
            } else {
                ep_ring_count++;
            }
            ep_ret_ring[ep_ring_head] = r;
            ep_len_ring[ep_ring_head] = l;
            ep_ret_sum += r;
            ep_len_sum += l;
            for (uint32_t c = 0; c < num_cm; ++c) {
                float cv = sb->metrics[c][slot];
                cm_ring[c][ep_ring_head] = cv;
                cm_sum[c] += cv;
            }
            ep_ring_head = (ep_ring_head + 1u) % EP_WINDOW;
        }
        last_stats_idx = cur;
    };

    uint32_t cur_obs_slot = 0u;
    uint32_t write_pos    = 0u;
    uint32_t cur_rb_size  = 0u;
    uint64_t total_steps  = 0ULL;
    uint32_t total_updates = 0u;
    uint32_t sample_seed  = static_cast<uint32_t>(cfg.seed ^ 0xA5A5A5A5u);
    bool     had_nan      = false;

    const double t_start = td3_now_sec();
    double last_print = t_start;
    const float base_lr = cfg.lr;

    for (uint32_t iter = 1u; iter <= total_iters; ++iter) {
        const float frac = 1.0f - static_cast<float>(iter - 1u) / static_cast<float>(std::max(1u, total_iters));
        const float cur_lr = cfg.anneal_lr ? std::max(base_lr * frac, base_lr * 0.05f) : base_lr;
        const bool in_warmup = (cur_rb_size < warmup_steps);

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            // 1. Collect K_roll parallel steps across B GPU envs & push to GPU Replay Buffer
            for (uint32_t k = 0; k < K_roll; ++k) {
                const uint32_t nxt_obs_slot = 1u - cur_obs_slot;
                id<MTLBuffer> actor_in_buf = obs_buf[cur_obs_slot].buf;
                size_t        actor_in_off = obs_buf[cur_obs_slot].offset_bytes;
                if (use_rms) {
                    BiasActParams bp{B, obs_dim, obs_dim_pad, 1.0f};
                    [enc setBuffer:obs_buf[cur_obs_slot].buf offset:obs_buf[cur_obs_slot].offset_bytes atIndex:0];
                    [enc setBuffer:obs_norm_buf.buf          offset:obs_norm_buf.offset_bytes          atIndex:1];
                    [enc setBuffer:rms_mean.buf              offset:rms_mean.offset_bytes              atIndex:2];
                    [enc setBuffer:rms_inv_std.buf           offset:rms_inv_std.offset_bytes           atIndex:3];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                    dispatch_2d(enc, pso_norm_obs_f16, obs_dim_pad, B, 32u, 8u);
                    actor_in_buf = obs_norm_buf.buf;
                    actor_in_off = obs_norm_buf.offset_bytes;
                }

                if (!in_warmup) {
                    net.encode_mlp2_fwd(enc, actor_in_buf, actor_in_off, B, obs_dim_pad, act_pad, net.act_w16_arena.buf,
                                        net.Wa1, net.ba1, net.Wa2, net.ba2, net.Wa3, net.ba3,
                                        net.s_a_h1, net.s_a_h1, net.s_a_h2, net.s_a_h2, net.s_a_raw, 0u);
                }

                Td3Params ep_ex{};
                ep_ex.B = B; ep_ex.act_dim = act_dim;
                ep_ex.explore_noise = in_warmup ? -1.0f : cfg.td3_explore_noise;
                [enc setBuffer:net.s_a_raw.buf offset:net.s_a_raw.offset_bytes atIndex:0];
                [enc setBuffer:policy_rngs.buf offset:policy_rngs.offset_bytes atIndex:1];
                [enc setBuffer:actions_buf.buf offset:actions_buf.offset_bytes atIndex:2];
                [enc setBytes:&ep_ex length:sizeof(ep_ex) atIndex:3];
                dispatch_1d(enc, pso_explore, B, 256u);

                EnvKernelParams evp{B, obs_dim, obs_dim_pad,
                                    static_cast<uint32_t>((cfg.seed + iter * 997u + k) & 0xFFFFFFFFu),
                                    static_cast<uint32_t>(cfg.seed >> 32),
                                    act_dim, act_dim, std::clamp(cfg.difficulty, 0.0f, 1.0f), 0u, 0u, 0u, 0u};
                [enc setBuffer:env_states.buf           offset:env_states.offset_bytes           atIndex:0];
                [enc setBuffer:actions_buf.buf          offset:actions_buf.offset_bytes          atIndex:1];
                [enc setBuffer:obs_buf[nxt_obs_slot].buf offset:obs_buf[nxt_obs_slot].offset_bytes atIndex:2];
                [enc setBuffer:rew_buf.buf              offset:rew_buf.offset_bytes              atIndex:3];
                [enc setBuffer:done_buf.buf             offset:done_buf.offset_bytes             atIndex:4];
                [enc setBuffer:stats_tensor.buf         offset:stats_tensor.offset_bytes         atIndex:5];
                [enc setBytes:&evp length:sizeof(evp) atIndex:6];
                [enc setBuffer:masks_dummy.buf          offset:masks_dummy.offset_bytes          atIndex:7];
                [enc setBuffer:cobs_dummy.buf           offset:cobs_dummy.offset_bytes           atIndex:8];
                dispatch_1d(enc, gplug.pso_step, (K_agents > 1u) ? (B / K_agents) : B);

                Td3Params pp{};
                pp.B = B; pp.obs_dim = obs_dim; pp.obs_dim_pad = obs_dim_pad; pp.act_dim = act_dim;
                pp.replay_cap = replay_cap; pp.write_pos = write_pos;
                [enc setBuffer:obs_buf[cur_obs_slot].buf offset:obs_buf[cur_obs_slot].offset_bytes atIndex:0];
                [enc setBuffer:obs_buf[nxt_obs_slot].buf offset:obs_buf[nxt_obs_slot].offset_bytes atIndex:1];
                [enc setBuffer:actions_buf.buf           offset:actions_buf.offset_bytes           atIndex:2];
                [enc setBuffer:rew_buf.buf               offset:rew_buf.offset_bytes               atIndex:3];
                [enc setBuffer:done_buf.buf              offset:done_buf.offset_bytes              atIndex:4];
                [enc setBuffer:rb_obs.buf                offset:rb_obs.offset_bytes                atIndex:5];
                [enc setBuffer:rb_nobs.buf               offset:rb_nobs.offset_bytes               atIndex:6];
                [enc setBuffer:rb_act.buf                offset:rb_act.offset_bytes                atIndex:7];
                [enc setBuffer:rb_rew.buf                offset:rb_rew.offset_bytes                atIndex:8];
                [enc setBuffer:rb_done.buf               offset:rb_done.offset_bytes               atIndex:9];
                [enc setBytes:&pp length:sizeof(pp) atIndex:10];
                dispatch_1d(enc, pso_push, B, 256u);

                if (use_rms) {
                    ObsRmsParams rp{B, obs_dim, obs_dim_pad, 0u};
                    [enc setBuffer:obs_buf[nxt_obs_slot].buf offset:obs_buf[nxt_obs_slot].offset_bytes atIndex:0];
                    [enc setBuffer:rms_count.buf   offset:rms_count.offset_bytes   atIndex:1];
                    [enc setBuffer:rms_mean.buf    offset:rms_mean.offset_bytes    atIndex:2];
                    [enc setBuffer:rms_m2.buf      offset:rms_m2.offset_bytes      atIndex:3];
                    [enc setBuffer:rms_inv_std.buf offset:rms_inv_std.offset_bytes atIndex:4];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                    dispatch_groups(enc, pso_obs_rms_f16, obs_dim, 256u);
                }

                write_pos   = (write_pos + B) % replay_cap;
                cur_rb_size = std::min(replay_cap, cur_rb_size + B);
                cur_obs_slot = nxt_obs_slot;
                total_steps += B;
            }

            // 2. Off-Policy Batched FastTD3 Gradient Updates (in the SAME compute encoder!)
            if (cur_rb_size >= warmup_steps) {
                for (uint32_t u = 0; u < U_per_iter; ++u) {
                    total_updates++;
                    sample_seed += 1u;

                    Td3Params tp{};
                    tp.N            = batch_size;
                    tp.B            = B;
                    tp.obs_dim      = obs_dim;
                    tp.obs_dim_pad  = obs_dim_pad;
                    tp.act_dim      = act_dim;
                    tp.sa_pad       = sa_pad;
                    tp.replay_cap   = replay_cap;
                    tp.cur_size     = cur_rb_size;
                    tp.gamma        = cfg.gamma;
                    tp.tau          = cfg.td3_tau;
                    tp.policy_noise = cfg.td3_policy_noise;
                    tp.noise_clip   = cfg.td3_noise_clip;
                    tp.inv_batch    = 1.0f / static_cast<float>(batch_size);
                    tp.use_obs_rms  = use_rms ? 1u : 0u;
                    tp.seed_step    = sample_seed;
                    tp.pre_act_reg  = 0.005f;

                    // Sample random batch from GPU replay buffer
                    [enc setBuffer:rb_obs.buf      offset:rb_obs.offset_bytes      atIndex:0];
                    [enc setBuffer:rb_nobs.buf     offset:rb_nobs.offset_bytes     atIndex:1];
                    [enc setBuffer:rb_act.buf      offset:rb_act.offset_bytes      atIndex:2];
                    [enc setBuffer:rb_rew.buf      offset:rb_rew.offset_bytes      atIndex:3];
                    [enc setBuffer:rb_done.buf     offset:rb_done.offset_bytes     atIndex:4];
                    [enc setBuffer:rms_mean.buf    offset:rms_mean.offset_bytes    atIndex:5];
                    [enc setBuffer:rms_inv_std.buf offset:rms_inv_std.offset_bytes atIndex:6];
                    [enc setBuffer:b_obs.buf       offset:b_obs.offset_bytes       atIndex:7];
                    [enc setBuffer:b_nobs.buf      offset:b_nobs.offset_bytes      atIndex:8];
                    [enc setBuffer:b_sa.buf        offset:b_sa.offset_bytes        atIndex:9];
                    [enc setBuffer:b_rew.buf       offset:b_rew.offset_bytes       atIndex:10];
                    [enc setBuffer:b_done.buf      offset:b_done.offset_bytes      atIndex:11];
                    [enc setBytes:&tp length:sizeof(tp) atIndex:12];
                    dispatch_1d(enc, pso_sample, batch_size, 256u);

                    // Critic Bellman update (Q1 + Q2)
                    net.encode_critic_grads(enc, b_nobs.buf, b_nobs.offset_bytes,
                                            b_sa.buf, b_sa.offset_bytes,
                                            b_rew.buf, b_rew.offset_bytes,
                                            b_done.buf, b_done.offset_bytes, tp);
                    net.encode_adamw(enc, net.q_w_arena, net.q_w16_arena, net.q_g_arena,
                                     net.q_m_arena, net.q_v_arena, net.q_step, cur_lr, 10.0f, 1e-4f);

                    // Delayed Actor + Polyak EMA Target update
                    if ((total_updates % pol_delay) == 0u) {
                        net.encode_actor_grads(enc, b_obs.buf, b_obs.offset_bytes, tp);
                        net.encode_adamw(enc, net.act_w_arena, net.act_w16_arena, net.act_g_arena,
                                         net.act_m_arena, net.act_v_arena, net.act_step, cur_lr, 10.0f, 1e-3f);
                        net.encode_polyak(enc, cfg.td3_tau);
                    }
                }
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }

        drain_stats();
        float ep_ret = (ep_ring_count > 0) ? static_cast<float>(ep_ret_sum / static_cast<double>(ep_ring_count)) : 0.0f;
        float ep_len = (ep_ring_count > 0) ? static_cast<float>(ep_len_sum / static_cast<double>(ep_ring_count)) : 0.0f;
        if (ep_ring_count > 0 && ep_ret > peak_return) peak_return = ep_ret;
        float q_loss = net.t_stats.host_ptr[0];
        float mean_q = net.t_stats.host_ptr[1];
        if (!std::isfinite(q_loss) || !std::isfinite(mean_q)) had_nan = true;

        if (!cfg.save_best_path.empty() && !had_nan && total_updates > 0u && ep_ring_count >= 64u && ep_ret > best_saved_return) {
            best_saved_return = ep_ret;
            net.copy_actor_to_puffernet(save_net, use_rms, &rms_count, &rms_mean, &rms_m2, &rms_inv_std);
            if (save_net.save_checkpoint(cfg.save_best_path)) saved_best_any = true;
        }

        double now = td3_now_sec();
        if (iter == 1u || iter == total_iters || (now - last_print) >= 0.5) {
            double sps = static_cast<double>(total_steps) / std::max(now - t_start, 1e-6);
            if (!cfg.quiet) {
                std::printf("[%5u/%5u] steps=%8llu | sps=%9.0f | ret=%7.3f len=%5.1f | qloss=%7.4f meanQ=%7.3f | rb=%u upd=%u lr=%.1e",
                            iter, total_iters, static_cast<unsigned long long>(total_steps), sps,
                            ep_ret, ep_len, q_loss, mean_q, cur_rb_size, total_updates, cur_lr);
                for (uint32_t c = 0; c < num_cm; ++c) {
                    float cv = (ep_ring_count > 0) ? static_cast<float>(cm_sum[c] / static_cast<double>(ep_ring_count)) : 0.0f;
                    std::printf(" | %s=%.3f", espec.custom_metric_names[c].c_str(), cv);
                }
                std::printf("\n");
                std::fflush(stdout);
            }
            if (log_fp) {
                std::fprintf(log_fp,
                    "{\"iter\":%u,\"steps\":%llu,\"elapsed_sec\":%.17g,\"total_sps\":%.17g,"
                    "\"ep_return\":%.9g,\"ep_length\":%.9g,\"q_loss\":%.9g,\"mean_q\":%.9g,\"lr\":%.9g",
                    iter, static_cast<unsigned long long>(total_steps), now - t_start, sps,
                    ep_ret, ep_len, q_loss, mean_q, cur_lr);
                for (uint32_t c = 0; c < num_cm; ++c) {
                    float cv = (ep_ring_count > 0) ? static_cast<float>(cm_sum[c] / static_cast<double>(ep_ring_count)) : 0.0f;
                    std::fprintf(log_fp, ",\"%s\":%.9g", espec.custom_metric_names[c].c_str(), cv);
                }
                std::fprintf(log_fp, "}\n");
                std::fflush(log_fp);
            }
            last_print = now;
        }
    }

    if (log_fp) std::fclose(log_fp);

    if (need_save_net) {
        net.copy_actor_to_puffernet(save_net, use_rms, &rms_count, &rms_mean, &rms_m2, &rms_inv_std);
        if (!cfg.save_path.empty()) {
            if (save_net.save_checkpoint(cfg.save_path) && !cfg.quiet) {
                std::printf("[metalpuffer] Saved FastTD3 actor checkpoint -> %s\n", cfg.save_path.c_str());
            }
        }
        if (!cfg.save_best_path.empty() && !saved_best_any) {
            save_net.save_checkpoint(cfg.save_best_path);
        }
        if (!cfg.export_infer_path.empty()) {
            if (save_net.export_infer(cfg.export_infer_path) && !cfg.quiet) {
                std::printf("[metalpuffer] Exported FastTD3 standalone inference -> %s\n", cfg.export_infer_path.c_str());
            }
        }
    }

    double elapsed = std::max(td3_now_sec() - t_start, 1e-6);
    float final_ret = (ep_ring_count > 0) ? static_cast<float>(ep_ret_sum / static_cast<double>(ep_ring_count)) : 0.0f;
    float final_len = (ep_ring_count > 0) ? static_cast<float>(ep_len_sum / static_cast<double>(ep_ring_count)) : 0.0f;
    if (peak_return < -1e20f) peak_return = final_ret;

    result.final_metrics.total_steps = total_steps;
    result.final_metrics.elapsed_sec = elapsed;
    result.final_metrics.total_sps   = static_cast<double>(total_steps) / elapsed;
    result.final_metrics.ep_return   = final_ret;
    result.final_metrics.ep_length   = final_len;
    result.final_metrics.had_nan     = had_nan;
    result.peak_ep_return            = peak_return;
    result.success                   = !had_nan;

    if (!cfg.quiet) {
        std::printf("\n[metalpuffer] Finished %s (gpu-fasttd3-fp16): steps=%llu | time=%.2fs | Total SPS=%.0f | final_ep_return=%.3f (peak=%.3f) | ep_len=%.1f | NaNs=%s",
                    espec.name.c_str(), static_cast<unsigned long long>(total_steps),
                    elapsed, result.final_metrics.total_sps, final_ret, peak_return, final_len, had_nan ? "YES" : "NO");
        for (uint32_t c = 0; c < num_cm; ++c) {
            float cv = (ep_ring_count > 0) ? static_cast<float>(cm_sum[c] / static_cast<double>(ep_ring_count)) : 0.0f;
            std::printf(" | %s=%.3f", espec.custom_metric_names[c].c_str(), cv);
        }
        std::printf("\n");
    }
    return result;
}

} // namespace mp
