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
#include <deque>
#include <vector>

namespace mp {

namespace {

struct RolloutSlot {
    Tensor obs;        // [T + 1, B, obs_dim]
    Tensor actions;    // [T, B] int32
    Tensor logprobs;   // [T, B] float
    Tensor values;     // [T, B] float
    Tensor rewards;    // [T, B] float
    Tensor dones;      // [T + 1, B] float
    Tensor last_value; // [B] float
    Tensor advantages; // [T, B] float
    Tensor returns;    // [T, B] float
    Tensor h0_saved;   // [L, B, H] float

    // Pre-allocated MPSMatrix views for obs[0..T] (zero hot-loop allocs)
    std::vector<MPSMatrix*> obs_mats_full;          // GPU mode: [T + 1] of [B, obs_dim]
    std::vector<MPSMatrix*> obs_mats_half[2];       // CPU ping-pong: [T + 1] of [B/2, obs_dim]
};

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static void init_cpu_envs(EnvType env_type, void* states, float* obs0, uint32_t B, uint64_t seed) {
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t chunks = 8u;
    dispatch_apply(chunks, q, ^(size_t c) {
        uint32_t start = static_cast<uint32_t>((static_cast<uint64_t>(B) * c) / chunks);
        uint32_t end   = static_cast<uint32_t>((static_cast<uint64_t>(B) * (c + 1)) / chunks);
        if (env_type == EnvType::Squared) {
            auto* st = reinterpret_cast<SquaredState*>(states);
            for (uint32_t i = start; i < end; ++i) {
                squared_init_one(&st[i], obs0 + static_cast<size_t>(i) * SQUARED_OBS_DIM, seed, i);
            }
        } else if (env_type == EnvType::Snake) {
            auto* st = reinterpret_cast<SnakeState*>(states);
            for (uint32_t i = start; i < end; ++i) {
                snake_init_one(&st[i], obs0 + static_cast<size_t>(i) * SNAKE_OBS_DIM, seed, i);
            }
        } else {
            auto* st = reinterpret_cast<BreakoutState*>(states);
            for (uint32_t i = start; i < end; ++i) {
                breakout_init_one(&st[i], obs0 + static_cast<size_t>(i) * BREAKOUT_OBS_DIM, seed, i);
            }
        }
    });
}

// Zero-copy UMA step over [start_env, start_env + count) via PufferEnv ABI across P-cores
static void step_cpu_slice(
    const PufferEnv& penv,
    uint32_t start_env,
    uint32_t count
) {
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t chunks = (count >= 256u) ? 8u : 1u;
    dispatch_apply(chunks, q, ^(size_t c) {
        uint32_t s_off = static_cast<uint32_t>((static_cast<uint64_t>(count) * c) / chunks);
        uint32_t e_off = static_cast<uint32_t>((static_cast<uint64_t>(count) * (c + 1)) / chunks);
        uint32_t lo = start_env + s_off;
        uint32_t hi = start_env + e_off;
        if (penv.env_id == ENV_SQUARED) {
            auto* st = reinterpret_cast<SquaredState*>(penv.state);
            for (uint32_t i = lo; i < hi; ++i) {
                squared_step_one(
                    &st[i],
                    penv.actions[i],
                    penv.observations + static_cast<size_t>(i) * SQUARED_OBS_DIM,
                    &penv.rewards[i],
                    &penv.terminals[i],
                    &penv.truncations[i],
                    &penv.dones_f32[i],
                    penv.stats
                );
            }
        } else if (penv.env_id == ENV_SNAKE) {
            auto* st = reinterpret_cast<SnakeState*>(penv.state);
            for (uint32_t i = lo; i < hi; ++i) {
                snake_step_one(
                    &st[i],
                    penv.actions[i],
                    penv.observations + static_cast<size_t>(i) * SNAKE_OBS_DIM,
                    &penv.rewards[i],
                    &penv.terminals[i],
                    &penv.truncations[i],
                    &penv.dones_f32[i],
                    penv.stats
                );
            }
        } else {
            auto* st = reinterpret_cast<BreakoutState*>(penv.state);
            for (uint32_t i = lo; i < hi; ++i) {
                breakout_step_one(
                    &st[i],
                    penv.actions[i],
                    penv.observations + static_cast<size_t>(i) * BREAKOUT_OBS_DIM,
                    &penv.rewards[i],
                    &penv.terminals[i],
                    &penv.truncations[i],
                    &penv.dones_f32[i],
                    penv.stats
                );
            }
        }
    });
}

static void capture_env0(EnvType env, const void* env_states, Env0Snapshot& snap) {
    snap.env = env;
    if (env == EnvType::Squared) {
        std::memcpy(&snap.sq, env_states, sizeof(SquaredState));
    } else if (env == EnvType::Snake) {
        std::memcpy(&snap.sn, env_states, sizeof(SnakeState));
    } else {
        std::memcpy(&snap.br, env_states, sizeof(BreakoutState));
    }
}

} // namespace

TrainResult run_ppo_training(const MetalCtx& ctx, const EngineConfig& cfg_in) {
    TrainResult result{};
    EngineConfig cfg = cfg_in;
    const EnvSpec espec = get_env_spec(cfg.env);

    // Ensure clean divisibility for ping-pong halves & minibatches
    if (cfg.backend == BackendType::CPU && (cfg.num_envs & 1u)) {
        cfg.num_envs += 1u;
    }
    if (cfg.num_minibatches == 0) cfg.num_minibatches = 1;
    if (cfg.num_envs < cfg.num_minibatches) cfg.num_minibatches = cfg.num_envs;
    while (cfg.num_envs % cfg.num_minibatches != 0 && cfg.num_minibatches > 1) {
        cfg.num_minibatches--;
    }

    const uint32_t B       = cfg.num_envs;
    const uint32_t B_half  = B / 2u;
    const uint32_t T       = cfg.bptt_horizon;
    const uint32_t H       = cfg.hidden_size;
    const uint32_t L       = std::min(cfg.num_layers, MAX_LAYERS);
    const uint32_t A       = espec.num_actions;
    const uint32_t obs_dim = espec.obs_dim;
    const uint32_t MB      = B / cfg.num_minibatches;
    const uint32_t N_mb    = T * MB;
    const uint32_t steps_per_iter = B * T;
    const uint32_t total_iters = static_cast<uint32_t>((cfg.total_steps + steps_per_iter - 1ULL) / steps_per_iter);
    const uint32_t total_updates_per_iter = cfg.update_epochs * cfg.num_minibatches;
    const uint32_t num_slots = cfg.async_mode ? 2u : 1u;

    // 1. Initialize PufferNet (5 static arenas: weights, grads, opt_m, opt_v, activations)
    const uint32_t rollout_batch = (cfg.backend == BackendType::CPU) ? B_half : B;
    PufferNet net;
    net.init(ctx, obs_dim, H, L, A, rollout_batch, T, MB, cfg.seed, false);

    if (!cfg.load_path.empty()) {
        if (!net.load_checkpoint(cfg.load_path)) {
            return result;
        }
    }

    // 2. Register and finalize single static contiguous Rollout Arena
    Arena rollout_arena;
    RolloutSlot slots[2];
    for (uint32_t s = 0; s < num_slots; ++s) {
        rollout_arena.reg(slots[s].obs,        {T + 1u, B, obs_dim});
        rollout_arena.reg(slots[s].actions,    {T, B}, sizeof(int32_t));
        rollout_arena.reg(slots[s].logprobs,   {T, B});
        rollout_arena.reg(slots[s].values,     {T, B});
        rollout_arena.reg(slots[s].rewards,    {T, B});
        rollout_arena.reg(slots[s].dones,      {T + 1u, B});
        rollout_arena.reg(slots[s].last_value, {B});
        rollout_arena.reg(slots[s].advantages, {T, B});
        rollout_arena.reg(slots[s].returns,    {T, B});
        rollout_arena.reg(slots[s].h0_saved,   {L, B, H});
    }

    Tensor h_state, h_boot, policy_rngs, env_states, stats_tensor;
    Tensor cpu_terminals, cpu_truncations;
    Tensor perm_tensor;
    Tensor mb_actions, mb_logprobs, mb_values, mb_dones, mb_adv, mb_ret;
    Tensor adv_partials, ppo_partials, norm_partials, metrics_array;

    rollout_arena.reg(h_state, {L, B, H});
    rollout_arena.reg(h_boot,  {L, B, H});
    rollout_arena.reg_bytes(policy_rngs, static_cast<size_t>(B) * sizeof(Pcg32));
    rollout_arena.reg_bytes(env_states,  static_cast<size_t>(B) * espec.state_bytes);
    rollout_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf));
    if (cfg.backend == BackendType::CPU) {
        rollout_arena.reg(cpu_terminals,   {B}, sizeof(uint8_t));
        rollout_arena.reg(cpu_truncations, {B}, sizeof(uint8_t));
    }

    rollout_arena.reg(perm_tensor, {cfg.update_epochs, B}, sizeof(uint32_t));
    rollout_arena.reg(mb_actions,  {N_mb}, sizeof(int32_t));
    rollout_arena.reg(mb_logprobs, {N_mb});
    rollout_arena.reg(mb_values,   {N_mb});
    rollout_arena.reg(mb_dones,    {N_mb});
    rollout_arena.reg(mb_adv,      {N_mb});
    rollout_arena.reg(mb_ret,      {N_mb});
    rollout_arena.reg(adv_partials,  {64u * 3u});
    rollout_arena.reg(ppo_partials,  {128u * 5u});
    rollout_arena.reg(norm_partials, {128u});
    rollout_arena.reg_bytes(metrics_array, static_cast<size_t>(total_updates_per_iter) * sizeof(PpoMetricsBuf));

    rollout_arena.finalize(ctx.device, "rollout");

    // Pre-allocate MPSMatrix views for obs[0..T] per slot (ZERO hot-loop allocs)
    const size_t step_obs_bytes = static_cast<size_t>(B) * obs_dim * sizeof(float);
    const size_t half_obs_bytes = static_cast<size_t>(B_half) * obs_dim * sizeof(float);
    for (uint32_t s = 0; s < num_slots; ++s) {
        if (cfg.backend == BackendType::GPU) {
            slots[s].obs_mats_full.resize(T + 1u);
            for (uint32_t t = 0; t <= T; ++t) {
                slots[s].obs_mats_full[t] = make_mps_matrix(slots[s].obs, B, obs_dim, t * step_obs_bytes);
            }
        } else {
            slots[s].obs_mats_half[0].resize(T + 1u);
            slots[s].obs_mats_half[1].resize(T + 1u);
            for (uint32_t t = 0; t <= T; ++t) {
                slots[s].obs_mats_half[0][t] = make_mps_matrix(slots[s].obs, B_half, obs_dim, t * step_obs_bytes);
                slots[s].obs_mats_half[1][t] = make_mps_matrix(slots[s].obs, B_half, obs_dim, t * step_obs_bytes + half_obs_bytes);
            }
        }
    }

    // Cache all PSOs once before the hot loop
    id<MTLComputePipelineState> pso_copy         = ctx.pso("copy_f32");
    id<MTLComputePipelineState> pso_rng_init     = ctx.pso("policy_rng_init");
    id<MTLComputePipelineState> pso_sample       = ctx.pso("sample_categorical_rollout");
    id<MTLComputePipelineState> pso_add_sc_bias  = ctx.pso("add_scalar_bias_out");
    id<MTLComputePipelineState> pso_gae          = ctx.pso("gae_compute");
    id<MTLComputePipelineState> pso_g_obs        = ctx.pso("gather_minibatch_obs");
    id<MTLComputePipelineState> pso_g_scal       = ctx.pso("gather_minibatch_scalars");
    id<MTLComputePipelineState> pso_g_h0         = ctx.pso("gather_minibatch_h0");
    id<MTLComputePipelineState> pso_adv_p1       = ctx.pso("adv_stats_p1");
    id<MTLComputePipelineState> pso_adv_p2       = ctx.pso("adv_stats_p2");
    id<MTLComputePipelineState> pso_ppo_p1       = ctx.pso("ppo_loss_grad_p1");
    id<MTLComputePipelineState> pso_ppo_fin      = ctx.pso("ppo_loss_metrics_finalize");
    id<MTLComputePipelineState> pso_norm_p1      = ctx.pso("grad_norm_sq_p1");
    id<MTLComputePipelineState> pso_adamw        = ctx.pso("adamw_fused_clip_step");

    id<MTLComputePipelineState> pso_env_init = nil;
    id<MTLComputePipelineState> pso_env_step = nil;
    if (cfg.env == EnvType::Squared) {
        pso_env_init = ctx.pso("env_squared_init");
        pso_env_step = ctx.pso("env_squared_step");
    } else if (cfg.env == EnvType::Snake) {
        pso_env_init = ctx.pso("env_snake_init");
        pso_env_step = ctx.pso("env_snake_step");
    } else {
        pso_env_init = ctx.pso("env_breakout_init");
        pso_env_step = ctx.pso("env_breakout_step");
    }

    // 3. One-time startup initialization (policy RNGs + initial env reset)
    {
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            SampleParams sp{B, A, static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFu), static_cast<uint32_t>(cfg.seed >> 32)};
            [enc setBuffer:policy_rngs.buf offset:policy_rngs.offset_bytes atIndex:0];
            [enc setBytes:&sp length:sizeof(sp) atIndex:1];
            dispatch_1d(enc, pso_rng_init, B);

            if (cfg.backend == BackendType::GPU) {
                EnvKernelParams ep{B, obs_dim, static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFu), static_cast<uint32_t>(cfg.seed >> 32)};
                [enc setBuffer:env_states.buf   offset:env_states.offset_bytes   atIndex:0];
                [enc setBuffer:slots[0].obs.buf offset:slots[0].obs.offset_bytes atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                dispatch_1d(enc, pso_env_init, B);
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        if (cfg.backend == BackendType::CPU) {
            init_cpu_envs(cfg.env, env_states.raw_ptr, slots[0].obs.host_ptr, B, cfg.seed);
        }
        // Mark initial dones[0, :] = 1.0f so initial hidden state starts cleanly at zero
        for (uint32_t b = 0; b < B; ++b) {
            slots[0].dones.host_ptr[b] = 1.0f;
        }
    }

    // Host RNG for sequence shuffling (zero allocations in loop!)
    Pcg32 host_rng;
    pcg32_seed(&host_rng, cfg.seed ^ 0x9E3779B97F4A7C15ULL, 777ULL);
    uint32_t* perm_ptr = perm_tensor.u32_ptr();

    auto fill_permutations = [&]() {
        for (uint32_t e = 0; e < cfg.update_epochs; ++e) {
            uint32_t* p = perm_ptr + static_cast<size_t>(e) * B;
            for (uint32_t i = 0; i < B; ++i) p[i] = i;
            for (uint32_t i = B - 1u; i > 0u; --i) {
                uint32_t j = pcg32_bounded(&host_rng, i + 1u);
                std::swap(p[i], p[j]);
            }
        }
    };

    // Helper: encode entire T-step GPU rollout + bootstrap into ONE MTLCommandBuffer
    const size_t h_layer_stride = static_cast<size_t>(B) * H * sizeof(float);
    auto encode_gpu_rollout = [&](id<MTLCommandBuffer> cmd, uint32_t slot_idx, uint32_t prev_slot_idx, bool copy_from_prev) {
        RolloutSlot& sl = slots[slot_idx];
        RolloutSlot& prev_sl = slots[prev_slot_idx];
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (copy_from_prev) {
                uint32_t obs_cnt = B * obs_dim;
                [enc setBuffer:prev_sl.obs.buf offset:prev_sl.obs.offset_bytes + T * step_obs_bytes atIndex:0];
                [enc setBuffer:sl.obs.buf      offset:sl.obs.offset_bytes                           atIndex:1];
                [enc setBytes:&obs_cnt length:sizeof(obs_cnt) atIndex:2];
                dispatch_1d(enc, pso_copy, obs_cnt);

                uint32_t dn_cnt = B;
                [enc setBuffer:prev_sl.dones.buf offset:prev_sl.dones.offset_bytes + T * B * sizeof(float) atIndex:0];
                [enc setBuffer:sl.dones.buf      offset:sl.dones.offset_bytes                              atIndex:1];
                [enc setBytes:&dn_cnt length:sizeof(dn_cnt) atIndex:2];
                dispatch_1d(enc, pso_copy, dn_cnt);
            }
            // Snapshot h_state -> sl.h0_saved
            uint32_t h_cnt = L * B * H;
            [enc setBuffer:h_state.buf     offset:h_state.offset_bytes     atIndex:0];
            [enc setBuffer:sl.h0_saved.buf offset:sl.h0_saved.offset_bytes atIndex:1];
            [enc setBytes:&h_cnt length:sizeof(h_cnt) atIndex:2];
            dispatch_1d(enc, pso_copy, h_cnt);
            [enc endEncoding];
        }

        const EnvKernelParams ep{B, obs_dim, 0u, 0u};
        const SampleParams sp{B, A, 0u, 0u};

        for (uint32_t t = 0; t < T; ++t) {
            const size_t tb_f32_off = static_cast<size_t>(t) * B * sizeof(float);
            const size_t tb_i32_off = static_cast<size_t>(t) * B * sizeof(int32_t);
            const size_t next_tb_f32_off = static_cast<size_t>(t + 1u) * B * sizeof(float);

            net.encode_rollout_step(
                cmd,
                sl.obs_mats_full[t],
                sl.dones.buf, sl.dones.offset_bytes + tb_f32_off,
                h_state.buf, h_state.offset_bytes, h_layer_stride,
                h_state.buf, h_state.offset_bytes
            );

            // Fused Sample + GPU Env Step in ONE compute encoder
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:net.r_raw_logits.buf offset:net.r_raw_logits.offset_bytes atIndex:0];
            [enc setBuffer:net.b_actor.buf      offset:net.b_actor.offset_bytes      atIndex:1];
            [enc setBuffer:net.r_raw_values.buf offset:net.r_raw_values.offset_bytes atIndex:2];
            [enc setBuffer:net.b_critic.buf     offset:net.b_critic.offset_bytes     atIndex:3];
            [enc setBuffer:policy_rngs.buf      offset:policy_rngs.offset_bytes      atIndex:4];
            [enc setBuffer:sl.actions.buf       offset:sl.actions.offset_bytes + tb_i32_off  atIndex:5];
            [enc setBuffer:sl.logprobs.buf      offset:sl.logprobs.offset_bytes + tb_f32_off atIndex:6];
            [enc setBuffer:sl.values.buf        offset:sl.values.offset_bytes + tb_f32_off   atIndex:7];
            [enc setBytes:&sp length:sizeof(sp) atIndex:8];
            dispatch_1d(enc, pso_sample, B);

            [enc setBuffer:env_states.buf   offset:env_states.offset_bytes                         atIndex:0];
            [enc setBuffer:sl.actions.buf   offset:sl.actions.offset_bytes + tb_i32_off            atIndex:1];
            [enc setBuffer:sl.obs.buf       offset:sl.obs.offset_bytes + (t + 1u) * step_obs_bytes atIndex:2];
            [enc setBuffer:sl.rewards.buf   offset:sl.rewards.offset_bytes + tb_f32_off            atIndex:3];
            [enc setBuffer:sl.dones.buf     offset:sl.dones.offset_bytes + next_tb_f32_off         atIndex:4];
            [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes                       atIndex:5];
            [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            dispatch_1d(enc, pso_env_step, B);
            [enc endEncoding];
        }

        // Bootstrap value on (obs[T], dones[T]) writing to scratch h_boot (preserves h_state!)
        net.encode_rollout_step(
            cmd,
            sl.obs_mats_full[T],
            sl.dones.buf, sl.dones.offset_bytes + static_cast<size_t>(T) * B * sizeof(float),
            h_state.buf, h_state.offset_bytes, h_layer_stride,
            h_boot.buf,  h_boot.offset_bytes
        );
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            uint32_t cnt = B;
            [enc setBuffer:net.r_raw_values.buf offset:net.r_raw_values.offset_bytes atIndex:0];
            [enc setBuffer:net.b_critic.buf     offset:net.b_critic.offset_bytes     atIndex:1];
            [enc setBuffer:sl.last_value.buf    offset:sl.last_value.offset_bytes    atIndex:2];
            [enc setBytes:&cnt length:sizeof(cnt) atIndex:3];
            dispatch_1d(enc, pso_add_sc_bias, B);
            [enc endEncoding];
        }
    };

    // Helper: CPU Zero-Copy UMA Ping-Pong Rollout (GPU Half A <-> CPU GCD Half B)
    auto run_cpu_pingpong_rollout = [&](uint32_t slot_idx, uint32_t prev_slot_idx, bool copy_from_prev, double& sync_accum_ms) {
        RolloutSlot& sl = slots[slot_idx];
        RolloutSlot& prev_sl = slots[prev_slot_idx];
        if (copy_from_prev) {
            std::memcpy(sl.obs.host_ptr, prev_sl.obs.host_ptr + static_cast<size_t>(T) * B * obs_dim, step_obs_bytes);
            std::memcpy(sl.dones.host_ptr, prev_sl.dones.host_ptr + static_cast<size_t>(T) * B, static_cast<size_t>(B) * sizeof(float));
        }
        std::memcpy(sl.h0_saved.host_ptr, h_state.host_ptr, h_state.byte_size());

        const SampleParams sp_half{B_half, A, 0u, 0u};
        const size_t half_h_bytes = static_cast<size_t>(B_half) * H * sizeof(float);

        auto launch_gpu_half = [&](uint32_t t, uint32_t half) -> id<MTLCommandBuffer> {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            const size_t base_elem = static_cast<size_t>(t) * B + static_cast<size_t>(half) * B_half;
            net.encode_rollout_step(
                cmd,
                sl.obs_mats_half[half][t],
                sl.dones.buf, sl.dones.offset_bytes + base_elem * sizeof(float),
                h_state.buf, h_state.offset_bytes + half * half_h_bytes, h_layer_stride,
                h_state.buf, h_state.offset_bytes + half * half_h_bytes
            );
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:net.r_raw_logits.buf offset:net.r_raw_logits.offset_bytes atIndex:0];
            [enc setBuffer:net.b_actor.buf      offset:net.b_actor.offset_bytes      atIndex:1];
            [enc setBuffer:net.r_raw_values.buf offset:net.r_raw_values.offset_bytes atIndex:2];
            [enc setBuffer:net.b_critic.buf     offset:net.b_critic.offset_bytes     atIndex:3];
            [enc setBuffer:policy_rngs.buf      offset:policy_rngs.offset_bytes + static_cast<size_t>(half) * B_half * sizeof(Pcg32) atIndex:4];
            [enc setBuffer:sl.actions.buf       offset:sl.actions.offset_bytes + base_elem * sizeof(int32_t) atIndex:5];
            [enc setBuffer:sl.logprobs.buf      offset:sl.logprobs.offset_bytes + base_elem * sizeof(float)  atIndex:6];
            [enc setBuffer:sl.values.buf        offset:sl.values.offset_bytes + base_elem * sizeof(float)    atIndex:7];
            [enc setBytes:&sp_half length:sizeof(sp_half) atIndex:8];
            dispatch_1d(enc, pso_sample, B_half);
            [enc endEncoding];
            [cmd commit];
            return cmd;
        };

        auto step_half = [&](uint32_t t, uint32_t half) {
            PufferEnv penv{};
            penv.observations = sl.obs.host_ptr + static_cast<size_t>(t + 1u) * B * obs_dim;
            penv.actions      = sl.actions.i32_ptr() + static_cast<size_t>(t) * B;
            penv.rewards      = sl.rewards.host_ptr + static_cast<size_t>(t) * B;
            penv.terminals    = cpu_terminals.u8_ptr();
            penv.truncations  = cpu_truncations.u8_ptr();
            penv.dones_f32    = sl.dones.host_ptr + static_cast<size_t>(t + 1u) * B;
            penv.stats        = stats_tensor.ptr<EpisodeStatsBuf>();
            penv.state        = env_states.raw_ptr;
            penv.num_envs     = B;
            penv.obs_dim      = obs_dim;
            penv.num_actions  = A;
            penv.env_id       = static_cast<uint32_t>(cfg.env);
            step_cpu_slice(penv, half * B_half, B_half);
        };

        // Ping-pong pipeline: Half A GPU <-> Half B CPU GCD, zero memcpy
        id<MTLCommandBuffer> cmdA = launch_gpu_half(0, 0);
        double sw0 = now_sec();
        [cmdA waitUntilCompleted];
        sync_accum_ms += (now_sec() - sw0) * 1000.0;

        for (uint32_t t = 0; t < T; ++t) {
            id<MTLCommandBuffer> cmdB = launch_gpu_half(t, 1);
            step_half(t, 0);
            double sw1 = now_sec();
            [cmdB waitUntilCompleted];
            sync_accum_ms += (now_sec() - sw1) * 1000.0;

            id<MTLCommandBuffer> nextA = nil;
            if (t + 1u < T) {
                nextA = launch_gpu_half(t + 1u, 0);
            }
            step_half(t, 1);
            if (nextA) {
                double sw2 = now_sec();
                [nextA waitUntilCompleted];
                sync_accum_ms += (now_sec() - sw2) * 1000.0;
            }
        }

        // Bootstrap value for both halves in one command buffer
        id<MTLCommandBuffer> cmdBoot = [ctx.queue commandBuffer];
        for (uint32_t half = 0; half < 2u; ++half) {
            const size_t base_elem = static_cast<size_t>(T) * B + static_cast<size_t>(half) * B_half;
            net.encode_rollout_step(
                cmdBoot,
                sl.obs_mats_half[half][T],
                sl.dones.buf, sl.dones.offset_bytes + base_elem * sizeof(float),
                h_state.buf, h_state.offset_bytes + half * half_h_bytes, h_layer_stride,
                h_boot.buf,  h_boot.offset_bytes + half * half_h_bytes
            );
            id<MTLComputeCommandEncoder> enc = [cmdBoot computeCommandEncoder];
            uint32_t cnt = B_half;
            [enc setBuffer:net.r_raw_values.buf offset:net.r_raw_values.offset_bytes atIndex:0];
            [enc setBuffer:net.b_critic.buf     offset:net.b_critic.offset_bytes     atIndex:1];
            [enc setBuffer:sl.last_value.buf    offset:sl.last_value.offset_bytes + static_cast<size_t>(half) * B_half * sizeof(float) atIndex:2];
            [enc setBytes:&cnt length:sizeof(cnt) atIndex:3];
            dispatch_1d(enc, pso_add_sc_bias, B_half);
            [enc endEncoding];
        }
        [cmdBoot commit];
        double sw3 = now_sec();
        [cmdBoot waitUntilCompleted];
        sync_accum_ms += (now_sec() - sw3) * 1000.0;
    };

    // Helper: encode GAE
    auto encode_gae = [&](id<MTLCommandBuffer> cmd, uint32_t slot_idx) {
        RolloutSlot& sl = slots[slot_idx];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        GaeParams gp{T, B, cfg.gamma, cfg.gae_lambda};
        [enc setBuffer:sl.rewards.buf    offset:sl.rewards.offset_bytes    atIndex:0];
        [enc setBuffer:sl.values.buf     offset:sl.values.offset_bytes     atIndex:1];
        [enc setBuffer:sl.dones.buf      offset:sl.dones.offset_bytes      atIndex:2];
        [enc setBuffer:sl.last_value.buf offset:sl.last_value.offset_bytes atIndex:3];
        [enc setBuffer:sl.advantages.buf offset:sl.advantages.offset_bytes atIndex:4];
        [enc setBuffer:sl.returns.buf    offset:sl.returns.offset_bytes    atIndex:5];
        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
        dispatch_1d(enc, pso_gae, B);
        [enc endEncoding];
    };

    // Helper: encode all PPO epochs * minibatches into ONE command buffer
    const uint32_t padded_params = net.padded_param_count();
    uint64_t adam_step = 0ULL;
    auto encode_ppo_train = [&](id<MTLCommandBuffer> cmd, uint32_t slot_idx, float cur_lr) {
        RolloutSlot& sl = slots[slot_idx];
        const PpoLossParams pp{N_mb, A, cfg.clip_coef, cfg.vf_coef, cfg.ent_coef, 1u};

        for (uint32_t e = 0; e < cfg.update_epochs; ++e) {
            const size_t perm_off = perm_tensor.offset_bytes + static_cast<size_t>(e) * B * sizeof(uint32_t);
            for (uint32_t mbi = 0; mbi < cfg.num_minibatches; ++mbi) {
                adam_step += 1ULL;
                const uint32_t m_idx = e * cfg.num_minibatches + mbi;
                const size_t metrics_off = metrics_array.offset_bytes + static_cast<size_t>(m_idx) * sizeof(PpoMetricsBuf);
                const GatherParams gp{T, B, MB, obs_dim, H, L, mbi * MB};

                // Stage 1: Gather sequence minibatch + Welford advantage stats (1 encoder)
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setBuffer:sl.obs.buf    offset:sl.obs.offset_bytes    atIndex:0];
                    [enc setBuffer:perm_tensor.buf offset:perm_off             atIndex:1];
                    [enc setBuffer:net.t_obs.buf offset:net.t_obs.offset_bytes atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    dispatch_1d(enc, pso_g_obs, N_mb * obs_dim);

                    [enc setBuffer:sl.actions.buf    offset:sl.actions.offset_bytes    atIndex:0];
                    [enc setBuffer:sl.logprobs.buf   offset:sl.logprobs.offset_bytes   atIndex:1];
                    [enc setBuffer:sl.values.buf     offset:sl.values.offset_bytes     atIndex:2];
                    [enc setBuffer:sl.dones.buf      offset:sl.dones.offset_bytes      atIndex:3];
                    [enc setBuffer:sl.advantages.buf offset:sl.advantages.offset_bytes atIndex:4];
                    [enc setBuffer:sl.returns.buf    offset:sl.returns.offset_bytes    atIndex:5];
                    [enc setBuffer:perm_tensor.buf   offset:perm_off                   atIndex:6];
                    [enc setBuffer:mb_actions.buf    offset:mb_actions.offset_bytes    atIndex:7];
                    [enc setBuffer:mb_logprobs.buf   offset:mb_logprobs.offset_bytes   atIndex:8];
                    [enc setBuffer:mb_values.buf     offset:mb_values.offset_bytes     atIndex:9];
                    [enc setBuffer:mb_dones.buf      offset:mb_dones.offset_bytes      atIndex:10];
                    [enc setBuffer:mb_adv.buf        offset:mb_adv.offset_bytes        atIndex:11];
                    [enc setBuffer:mb_ret.buf        offset:mb_ret.offset_bytes        atIndex:12];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:13];
                    dispatch_1d(enc, pso_g_scal, N_mb);

                    [enc setBuffer:sl.h0_saved.buf   offset:sl.h0_saved.offset_bytes   atIndex:0];
                    [enc setBuffer:perm_tensor.buf   offset:perm_off                   atIndex:1];
                    [enc setBuffer:net.t_h0_all.buf  offset:net.t_h0_all.offset_bytes  atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    dispatch_1d(enc, pso_g_h0, L * MB * H);

                    [enc setBuffer:mb_adv.buf        offset:mb_adv.offset_bytes        atIndex:0];
                    [enc setBuffer:adv_partials.buf  offset:adv_partials.offset_bytes  atIndex:1];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                    dispatch_groups(enc, pso_adv_p1, 64u, 256u);

                    [enc setBuffer:adv_partials.buf  offset:adv_partials.offset_bytes  atIndex:0];
                    [enc setBuffer:metrics_array.buf offset:metrics_off                atIndex:1];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                    dispatch_groups(enc, pso_adv_p2, 1u, 64u);
                    [enc endEncoding];
                }

                // Stage 2: PufferNet sequence forward
                net.encode_train_forward(cmd, mb_dones);

                // Stage 3: Fused PPO Clipped Loss + Analytical Gradients
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setBuffer:net.t_logits.buf   offset:net.t_logits.offset_bytes   atIndex:0];
                    [enc setBuffer:net.t_values.buf   offset:net.t_values.offset_bytes   atIndex:1];
                    [enc setBuffer:mb_actions.buf     offset:mb_actions.offset_bytes     atIndex:2];
                    [enc setBuffer:mb_logprobs.buf    offset:mb_logprobs.offset_bytes    atIndex:3];
                    [enc setBuffer:mb_values.buf      offset:mb_values.offset_bytes      atIndex:4];
                    [enc setBuffer:mb_adv.buf         offset:mb_adv.offset_bytes         atIndex:5];
                    [enc setBuffer:mb_ret.buf         offset:mb_ret.offset_bytes         atIndex:6];
                    [enc setBuffer:metrics_array.buf  offset:metrics_off                  atIndex:7];
                    [enc setBuffer:net.t_d_logits.buf offset:net.t_d_logits.offset_bytes atIndex:8];
                    [enc setBuffer:net.t_d_values.buf offset:net.t_d_values.offset_bytes atIndex:9];
                    [enc setBuffer:ppo_partials.buf   offset:ppo_partials.offset_bytes   atIndex:10];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:11];
                    dispatch_groups(enc, pso_ppo_p1, 128u, 256u);

                    [enc setBuffer:ppo_partials.buf  offset:ppo_partials.offset_bytes atIndex:0];
                    [enc setBuffer:metrics_array.buf offset:metrics_off               atIndex:1];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                    dispatch_groups(enc, pso_ppo_fin, 1u, 128u);
                    [enc endEncoding];
                }

                // Stage 4: Full Backprop through Heads -> Highway -> MinGRU -> Encoder
                net.encode_train_backward(cmd, mb_dones);

                // Stage 5: Single-kernel Global L2 Grad Clip + AdamW over flat contiguous arenas
                {
                    const float beta1 = 0.9f;
                    const float beta2 = 0.999f;
                    const float bc1_inv = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(adam_step))));
                    const float bc2_inv = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(adam_step))));
                    const AdamWParams ap{
                        padded_params, 128u, cur_lr, beta1, beta2, 1e-5f,
                        cfg.weight_decay, cfg.max_grad_norm, bc1_inv, bc2_inv
                    };
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setBuffer:net.grads_arena.buf offset:0 atIndex:0];
                    [enc setBuffer:norm_partials.buf   offset:norm_partials.offset_bytes atIndex:1];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                    dispatch_groups(enc, pso_norm_p1, 128u, 256u);

                    [enc setBuffer:net.weights_arena.buf offset:0 atIndex:0];
                    [enc setBuffer:net.grads_arena.buf   offset:0 atIndex:1];
                    [enc setBuffer:net.opt_m_arena.buf   offset:0 atIndex:2];
                    [enc setBuffer:net.opt_v_arena.buf   offset:0 atIndex:3];
                    [enc setBuffer:norm_partials.buf     offset:norm_partials.offset_bytes atIndex:4];
                    [enc setBuffer:metrics_array.buf     offset:metrics_off atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    dispatch_1d(enc, pso_adamw, padded_params, 256u);
                    [enc endEncoding];
                }
            }
        }
    };

    // 4. Metrics & Episode Rolling Window (fixed ring buffer, zero hot-loop allocs)
    static constexpr size_t EP_WINDOW = 512;
    float ep_ret_ring[EP_WINDOW];
    float ep_len_ring[EP_WINDOW];
    size_t ep_ring_count = 0;
    size_t ep_ring_head  = 0;
    double ep_ret_sum    = 0.0;
    double ep_len_sum    = 0.0;
    uint32_t last_stats_idx = 0;
    uint64_t total_episodes = 0;

    auto drain_episode_stats = [&]() {
        EpisodeStatsBuf* sb = stats_tensor.ptr<EpisodeStatsBuf>();
        uint32_t cur = __atomic_load_n(&sb->write_idx, __ATOMIC_RELAXED);
        uint32_t delta = cur - last_stats_idx;
        if (delta == 0u) return;
        total_episodes += delta;
        uint32_t to_read = (delta > STATS_RING_SIZE) ? STATS_RING_SIZE : delta;
        uint32_t start_idx = cur - to_read;
        for (uint32_t k = 0; k < to_read; ++k) {
            uint32_t slot = (start_idx + k) & STATS_RING_MASK;
            float r = sb->returns[slot];
            float l = sb->lengths[slot];
            if (ep_ring_count == EP_WINDOW) {
                ep_ret_sum -= ep_ret_ring[ep_ring_head];
                ep_len_sum -= ep_len_ring[ep_ring_head];
            } else {
                ep_ring_count++;
            }
            ep_ret_ring[ep_ring_head] = r;
            ep_len_ring[ep_ring_head] = l;
            ep_ret_sum += r;
            ep_len_sum += l;
            ep_ring_head = (ep_ring_head + 1u) % EP_WINDOW;
        }
        last_stats_idx = cur;
    };

    // 5. Launch Dashboard (ANSI TUI + optional HTTP/SSE Canvas server)
    Dashboard dash;
    dash.start(cfg);

    RuntimeMetrics m{};
    m.device_name      = ctx.device_name;
    m.env_name         = espec.name;
    m.backend_name     = (cfg.backend == BackendType::GPU) ? (cfg.async_mode ? "gpu-async" : "gpu")
                                                           : (cfg.async_mode ? "cpu-async" : "cpu");
    m.num_envs         = B;
    m.hidden_size      = H;
    m.total_params     = net.logical_param_count();
    m.uma_mb           = net.total_arena_mb() + rollout_arena.mb();
    m.target_steps     = cfg.total_steps;
    m.total_iterations = total_iters;

    Env0Snapshot env0{};
    const double t_global_start = now_sec();

    // Prime slot 0 if in --async mode (1-epoch CleanBa lag)
    if (cfg.async_mode) {
        @autoreleasepool {
            if (cfg.backend == BackendType::GPU) {
                id<MTLCommandBuffer> cmdR = [ctx.queue commandBuffer];
                encode_gpu_rollout(cmdR, 0u, 0u, false);
                encode_gae(cmdR, 0u);
                [cmdR commit];
                [cmdR waitUntilCompleted];
            } else {
                double dummy_sync = 0.0;
                run_cpu_pingpong_rollout(0u, 0u, false, dummy_sync);
                id<MTLCommandBuffer> cmdG = [ctx.queue commandBuffer];
                encode_gae(cmdG, 0u);
                [cmdG commit];
                [cmdG waitUntilCompleted];
            }
        }
    }

    // 6. Main Training Hot Loop (ZERO dynamic heap or GPU buffer allocations!)
    double ema_rollout_ms = 0.0;
    double ema_gae_ms     = 0.0;
    double ema_train_ms   = 0.0;
    double ema_sync_ms    = 0.0;
    bool   ema_init       = false;

    for (uint32_t it = 0; it < total_iters; ++it) {
        @autoreleasepool {
            const float frac = 1.0f - static_cast<float>(it) / static_cast<float>(std::max(1u, total_iters));
            const float cur_lr = cfg.anneal_lr ? std::max(cfg.lr * frac, cfg.lr * 0.02f) : cfg.lr;

            double iter_rollout_ms = 0.0;
            double iter_gae_ms     = 0.0;
            double iter_train_ms   = 0.0;
            double iter_sync_ms    = 0.0;
            const double t_iter_start = now_sec();

            fill_permutations();

            if (!cfg.async_mode) {
                // Synchronous path: GPU single-cmdbuf rollout + GAE + PPO train
                if (cfg.backend == BackendType::GPU) {
                    id<MTLCommandBuffer> cmdRoll = [ctx.queue commandBuffer];
                    encode_gpu_rollout(cmdRoll, 0u, 0u, it > 0u);
                    [cmdRoll commit];

                    id<MTLCommandBuffer> cmdGae = [ctx.queue commandBuffer];
                    encode_gae(cmdGae, 0u);
                    [cmdGae commit];

                    id<MTLCommandBuffer> cmdTrain = [ctx.queue commandBuffer];
                    encode_ppo_train(cmdTrain, 0u, cur_lr);
                    [cmdTrain commit];

                    [cmdTrain waitUntilCompleted];
                    double iter_wall_ms = (now_sec() - t_iter_start) * 1000.0;

                    iter_rollout_ms = (cmdRoll.GPUEndTime - cmdRoll.GPUStartTime) * 1000.0;
                    iter_gae_ms     = (cmdGae.GPUEndTime  - cmdGae.GPUStartTime)  * 1000.0;
                    iter_train_ms   = (cmdTrain.GPUEndTime - cmdTrain.GPUStartTime) * 1000.0;
                    iter_sync_ms    = std::max(0.0, iter_wall_ms - (iter_rollout_ms + iter_gae_ms + iter_train_ms));
                } else {
                    double r0 = now_sec();
                    run_cpu_pingpong_rollout(0u, 0u, it > 0u, iter_sync_ms);
                    iter_rollout_ms = (now_sec() - r0) * 1000.0;

                    id<MTLCommandBuffer> cmdGae = [ctx.queue commandBuffer];
                    encode_gae(cmdGae, 0u);
                    [cmdGae commit];

                    id<MTLCommandBuffer> cmdTrain = [ctx.queue commandBuffer];
                    encode_ppo_train(cmdTrain, 0u, cur_lr);
                    [cmdTrain commit];

                    double sw0 = now_sec();
                    [cmdTrain waitUntilCompleted];
                    iter_gae_ms   = (cmdGae.GPUEndTime - cmdGae.GPUStartTime) * 1000.0;
                    iter_train_ms = (cmdTrain.GPUEndTime - cmdTrain.GPUStartTime) * 1000.0;
                    iter_sync_ms += std::max(0.0, (now_sec() - sw0) * 1000.0 - (iter_gae_ms + iter_train_ms));
                }
            } else {
                // Async 1-epoch CleanBa-style double-buffered overlap:
                // Train on slot `train_slot` while collecting rollout into `roll_slot`
                const uint32_t train_slot = it & 1u;
                const uint32_t roll_slot  = (it + 1u) & 1u;

                if (cfg.backend == BackendType::GPU) {
                    // Pipeline train(train_slot) + rollout(roll_slot) + gae(roll_slot) without host wait between them
                    id<MTLCommandBuffer> cmdTrain = [ctx.queue commandBuffer];
                    encode_ppo_train(cmdTrain, train_slot, cur_lr);
                    [cmdTrain commit];

                    id<MTLCommandBuffer> cmdRoll = [ctx.queue commandBuffer];
                    encode_gpu_rollout(cmdRoll, roll_slot, train_slot, true);
                    [cmdRoll commit];

                    id<MTLCommandBuffer> cmdGae = [ctx.queue commandBuffer];
                    encode_gae(cmdGae, roll_slot);
                    [cmdGae commit];

                    double sw0 = now_sec();
                    [cmdGae waitUntilCompleted];
                    iter_train_ms   = (cmdTrain.GPUEndTime - cmdTrain.GPUStartTime) * 1000.0;
                    iter_rollout_ms = (cmdRoll.GPUEndTime  - cmdRoll.GPUStartTime)  * 1000.0;
                    iter_gae_ms     = (cmdGae.GPUEndTime   - cmdGae.GPUStartTime)   * 1000.0;
                    iter_sync_ms    = std::max(0.0, (now_sec() - sw0) * 1000.0 - (iter_train_ms + iter_rollout_ms + iter_gae_ms));
                } else {
                    // True CPU/GPU overlap: kick GPU train(train_slot) while CPU steps rollout(roll_slot)
                    id<MTLCommandBuffer> cmdTrain = [ctx.queue commandBuffer];
                    encode_ppo_train(cmdTrain, train_slot, cur_lr);
                    [cmdTrain commit];

                    double r0 = now_sec();
                    run_cpu_pingpong_rollout(roll_slot, train_slot, true, iter_sync_ms);
                    iter_rollout_ms = (now_sec() - r0) * 1000.0;

                    id<MTLCommandBuffer> cmdGae = [ctx.queue commandBuffer];
                    encode_gae(cmdGae, roll_slot);
                    [cmdGae commit];

                    double sw0 = now_sec();
                    [cmdGae waitUntilCompleted];
                    [cmdTrain waitUntilCompleted];
                    iter_train_ms = (cmdTrain.GPUEndTime - cmdTrain.GPUStartTime) * 1000.0;
                    iter_gae_ms   = (cmdGae.GPUEndTime   - cmdGae.GPUStartTime)   * 1000.0;
                    iter_sync_ms += std::max(0.0, (now_sec() - sw0) * 1000.0 - iter_gae_ms);
                }
            }

            // Smooth timing breakdown
            if (!ema_init) {
                ema_rollout_ms = iter_rollout_ms;
                ema_gae_ms     = iter_gae_ms;
                ema_train_ms   = iter_train_ms;
                ema_sync_ms    = iter_sync_ms;
                ema_init       = true;
            } else {
                const double alpha = 0.15;
                ema_rollout_ms = (1.0 - alpha) * ema_rollout_ms + alpha * iter_rollout_ms;
                ema_gae_ms     = (1.0 - alpha) * ema_gae_ms     + alpha * iter_gae_ms;
                ema_train_ms   = (1.0 - alpha) * ema_train_ms   + alpha * iter_train_ms;
                ema_sync_ms    = (1.0 - alpha) * ema_sync_ms    + alpha * iter_sync_ms;
            }

            // Aggregate PPO metrics from all minibatches in this iteration
            const PpoMetricsBuf* mb_m = metrics_array.ptr<PpoMetricsBuf>();
            double pg_sum = 0.0, vf_sum = 0.0, ent_sum = 0.0, kl_sum = 0.0, cf_sum = 0.0, gn_sum = 0.0;
            bool nan_seen = false;
            for (uint32_t k = 0; k < total_updates_per_iter; ++k) {
                pg_sum  += mb_m[k].pg_loss;
                vf_sum  += mb_m[k].vf_loss;
                ent_sum += mb_m[k].ent_loss;
                kl_sum  += mb_m[k].approx_kl;
                cf_sum  += mb_m[k].clipfrac;
                gn_sum  += mb_m[k].grad_norm;
                if (!std::isfinite(mb_m[k].pg_loss) || !std::isfinite(mb_m[k].vf_loss) ||
                    !std::isfinite(mb_m[k].grad_norm)) {
                    nan_seen = true;
                }
            }
            const double inv_u = 1.0 / static_cast<double>(total_updates_per_iter);

            drain_episode_stats();

            m.iteration      = it + 1u;
            m.total_steps    = static_cast<uint64_t>(it + 1u) * steps_per_iter;
            m.total_episodes = total_episodes;
            m.elapsed_sec    = now_sec() - t_global_start;
            m.total_sps      = (m.elapsed_sec > 1e-6) ? (static_cast<double>(m.total_steps) / m.elapsed_sec) : 0.0;
            m.rollout_ms     = ema_rollout_ms;
            m.gae_ms         = ema_gae_ms;
            m.train_ms       = ema_train_ms;
            m.sync_ms        = ema_sync_ms;
            m.rollout_sps    = (ema_rollout_ms > 1e-4) ? (static_cast<double>(steps_per_iter) / (ema_rollout_ms * 1e-3)) : 0.0;
            m.train_sps      = (ema_train_ms   > 1e-4) ? (static_cast<double>(steps_per_iter) / (ema_train_ms   * 1e-3)) : 0.0;

            m.ep_return      = (ep_ring_count > 0) ? static_cast<float>(ep_ret_sum / static_cast<double>(ep_ring_count)) : 0.0f;
            m.ep_length      = (ep_ring_count > 0) ? static_cast<float>(ep_len_sum / static_cast<double>(ep_ring_count)) : 0.0f;
            m.policy_loss    = static_cast<float>(pg_sum * inv_u);
            m.value_loss     = static_cast<float>(vf_sum * inv_u);
            m.entropy        = static_cast<float>(ent_sum * inv_u);
            m.approx_kl      = static_cast<float>(kl_sum * inv_u);
            m.clipfrac       = static_cast<float>(cf_sum * inv_u);
            m.grad_norm      = static_cast<float>(gn_sum * inv_u);
            m.lr             = cur_lr;
            if (nan_seen) m.had_nan = true;

            if (ep_ring_count >= 16 && m.ep_return > result.peak_ep_return) {
                result.peak_ep_return = m.ep_return;
            }

            const bool is_last = (it + 1u == total_iters);
            capture_env0(cfg.env, env_states.raw_ptr, env0);
            dash.update(m, env0, is_last);

            if (m.had_nan) {
                std::fprintf(stderr, "\n[metalpuffer] ERROR: NaN detected at iteration %u!\n", it + 1u);
                break;
            }
        }
    }

    dash.stop();

    if (!cfg.save_path.empty()) {
        if (net.save_checkpoint(cfg.save_path) && !cfg.quiet) {
            std::printf("[metalpuffer] Saved checkpoint to %s (%.2f MB)\n",
                        cfg.save_path.c_str(), net.weights_arena.mb());
        }
    }

    result.final_metrics = m;
    result.success = !m.had_nan;
    return result;
}

} // namespace mp
