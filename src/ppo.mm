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

struct RolloutSlot {
    Tensor obs;        // GPU+fp16: [T+1, B, obs_dim_pad] half; else [T+1, B, obs_dim] float
    Tensor actions;    // [T, B, action_stride] uint32 (int32 or float bits)
    Tensor logprobs;   // [T, B] float
    Tensor values;     // [T, B] float
    Tensor rewards;    // [T, B] float
    Tensor dones;      // [T+1, B] float
    Tensor last_value; // [B] float
    Tensor advantages; // [T, B] float
    Tensor returns;    // [T, B] float
    Tensor h0_saved;   // [L, B, H] (half in fp16, float in fp32)

    std::vector<MPSMatrix*> obs_mats_full;    // GPU mode: [T + 1]
    std::vector<MPSMatrix*> obs_mats_half[2]; // CPU fp32 mode (aligned obs_dim): [T + 1]
};

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

struct LoadedEnv {
    EnvSpec                     espec{};
    CpuPlugin                   cpu_plugin;
    GpuMetalPlugin              gpu_plugin;
    id<MTLComputePipelineState> pso_env_init = nil;
    id<MTLComputePipelineState> pso_env_step = nil;

    bool load(const MetalCtx& ctx, EngineConfig& cfg) {
        if (!cfg.env_lib_path.empty() && !cfg.env_metal_path.empty()) {
            std::fprintf(stderr, "[metalpuffer] ERROR: cannot specify both --env-lib and --env-metal\n");
            return false;
        }
        if (!cfg.env_lib_path.empty()) {
            if (cfg.backend_explicit && cfg.backend == BackendType::GPU) {
                std::fprintf(stderr, "[metalpuffer] WARNING: --env-lib is a CPU C11 plugin; switching backend to cpu\n");
            }
            cfg.backend = BackendType::CPU;
            cfg.env = EnvType::PluginCpu;
            if (!cpu_plugin.load(cfg.env_lib_path)) return false;
            espec = cpu_plugin.env_spec;
            return true;
        }
        if (!cfg.env_metal_path.empty()) {
            if (cfg.backend_explicit && cfg.backend == BackendType::CPU) {
                std::fprintf(stderr, "[metalpuffer] WARNING: --env-metal is a GPU Metal plugin; switching backend to gpu\n");
            }
            cfg.backend = BackendType::GPU;
            cfg.env = EnvType::PluginGpu;
            const bool gpu_obs_f16 = cfg.use_fp16;
            if (!gpu_plugin.load(ctx, cfg.env_metal_path, gpu_obs_f16)) return false;
            espec = gpu_plugin.env_spec;
            pso_env_init = gpu_plugin.pso_init;
            pso_env_step = gpu_plugin.pso_step;
            return true;
        }

        espec = get_env_spec(cfg.env);
        const bool gpu_obs_f16 = (cfg.backend == BackendType::GPU) && cfg.use_fp16;
        if (cfg.env == EnvType::Squared) {
            pso_env_init = ctx.pso(gpu_obs_f16 ? "env_squared_init_f16"  : "env_squared_init");
            pso_env_step = ctx.pso(gpu_obs_f16 ? "env_squared_step_f16"  : "env_squared_step");
        } else if (cfg.env == EnvType::Snake) {
            pso_env_init = ctx.pso(gpu_obs_f16 ? "env_snake_init_f16"    : "env_snake_init");
            pso_env_step = ctx.pso(gpu_obs_f16 ? "env_snake_step_f16"    : "env_snake_step");
        } else {
            pso_env_init = ctx.pso(gpu_obs_f16 ? "env_breakout_init_f16" : "env_breakout_init");
            pso_env_step = ctx.pso(gpu_obs_f16 ? "env_breakout_step_f16" : "env_breakout_step");
        }
        return true;
    }
};

static void init_cpu_envs(const LoadedEnv& lenv, void* states, float* obs0, uint32_t B, uint64_t seed) {
    if (lenv.espec.type == EnvType::PluginCpu) {
        lenv.cpu_plugin.fn_init(states, obs0, B, seed);
        return;
    }
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t chunks = 8u;
    const EnvType env_type = lenv.espec.type;
    dispatch_apply(chunks, q, ^(size_t c) {
        uint32_t start = static_cast<uint32_t>((static_cast<uint64_t>(B) * c) / chunks);
        uint32_t end   = static_cast<uint32_t>((static_cast<uint64_t>(B) * (c + 1)) / chunks);
        if (env_type == EnvType::Squared) {
            auto* st = reinterpret_cast<SquaredState*>(states);
            for (uint32_t i = start; i < end; ++i)
                squared_init_one(&st[i], obs0 + static_cast<size_t>(i) * SQUARED_OBS_DIM, seed, i);
        } else if (env_type == EnvType::Snake) {
            auto* st = reinterpret_cast<SnakeState*>(states);
            for (uint32_t i = start; i < end; ++i)
                snake_init_one(&st[i], obs0 + static_cast<size_t>(i) * SNAKE_OBS_DIM, seed, i);
        } else {
            auto* st = reinterpret_cast<BreakoutState*>(states);
            for (uint32_t i = start; i < end; ++i)
                breakout_init_one(&st[i], obs0 + static_cast<size_t>(i) * BREAKOUT_OBS_DIM, seed, i);
        }
    });
}

static void step_cpu_slice(const LoadedEnv& lenv, const PufferEnv& penv, uint32_t start_agent, uint32_t count) {
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t K = std::max(1u, lenv.espec.agents_per_env);
    const uint32_t num_teams = count / K;
    const uint32_t chunks = (num_teams >= 64u) ? 8u : 1u;

    if (lenv.espec.type == EnvType::PluginCpu) {
        mp_plugin_step_fn step_fn = lenv.cpu_plugin.fn_step;
        dispatch_apply(chunks, q, ^(size_t c) {
            uint32_t t_lo = static_cast<uint32_t>((static_cast<uint64_t>(num_teams) * c) / chunks);
            uint32_t t_hi = static_cast<uint32_t>((static_cast<uint64_t>(num_teams) * (c + 1)) / chunks);
            if (t_hi > t_lo) {
                step_fn(&penv, start_agent + t_lo * K, (t_hi - t_lo) * K);
            }
        });
        return;
    }

    dispatch_apply(chunks, q, ^(size_t c) {
        uint32_t lo = start_agent + static_cast<uint32_t>((static_cast<uint64_t>(count) * c) / chunks);
        uint32_t hi = start_agent + static_cast<uint32_t>((static_cast<uint64_t>(count) * (c + 1)) / chunks);
        if (penv.env_id == ENV_SQUARED) {
            auto* st = reinterpret_cast<SquaredState*>(penv.state);
            for (uint32_t i = lo; i < hi; ++i)
                squared_step_one(&st[i], penv.actions[i],
                                 penv.observations + static_cast<size_t>(i) * SQUARED_OBS_DIM,
                                 &penv.rewards[i], &penv.terminals[i], &penv.truncations[i],
                                 &penv.dones_f32[i], penv.stats);
        } else if (penv.env_id == ENV_SNAKE) {
            auto* st = reinterpret_cast<SnakeState*>(penv.state);
            for (uint32_t i = lo; i < hi; ++i)
                snake_step_one(&st[i], penv.actions[i],
                               penv.observations + static_cast<size_t>(i) * SNAKE_OBS_DIM,
                               &penv.rewards[i], &penv.terminals[i], &penv.truncations[i],
                               &penv.dones_f32[i], penv.stats);
        } else {
            auto* st = reinterpret_cast<BreakoutState*>(penv.state);
            for (uint32_t i = lo; i < hi; ++i)
                breakout_step_one(&st[i], penv.actions[i],
                                  penv.observations + static_cast<size_t>(i) * BREAKOUT_OBS_DIM,
                                  &penv.rewards[i], &penv.terminals[i], &penv.truncations[i],
                                  &penv.dones_f32[i], penv.stats);
        }
    });
}

static void capture_env0(const EnvSpec& espec, const void* env_states, Env0Snapshot& snap) {
    snap.env         = espec.type;
    snap.plugin_name = espec.name;
    if (espec.type == EnvType::Squared)       std::memcpy(&snap.sq, env_states, sizeof(SquaredState));
    else if (espec.type == EnvType::Snake)    std::memcpy(&snap.sn, env_states, sizeof(SnakeState));
    else if (espec.type == EnvType::Breakout) std::memcpy(&snap.br, env_states, sizeof(BreakoutState));
}

static uint32_t align_num_envs(uint32_t n, uint32_t align) {
    if (align <= 1u) return std::max(1u, n);
    uint32_t rem = n % align;
    return (rem == 0u && n > 0u) ? n : (n + (align - rem));
}

} // namespace

// ============================================================================
// PPO Training Engine (GPU Single-CmdBuf + CPU Zero-Copy UMA Ping-Pong)
// ============================================================================
TrainResult run_ppo_training(const MetalCtx& ctx, const EngineConfig& cfg_in) {
    TrainResult result{};
    EngineConfig cfg = cfg_in;

    LoadedEnv lenv;
    if (!lenv.load(ctx, cfg)) return result;
    const EnvSpec& espec = lenv.espec;

    // Enforce multi-agent alignment so CPU ping-pong never splits a team across halves
    const uint32_t K_agents = std::max(1u, espec.agents_per_env);
    const uint32_t b_align  = (cfg.backend == BackendType::CPU) ? (2u * K_agents) : K_agents;
    cfg.num_envs = align_num_envs(cfg.num_envs, b_align);
    if (cfg.num_minibatches == 0) cfg.num_minibatches = 1;
    if (cfg.num_envs < cfg.num_minibatches) cfg.num_minibatches = cfg.num_envs;
    while (cfg.num_envs % cfg.num_minibatches != 0 && cfg.num_minibatches > 1) cfg.num_minibatches--;

    const bool       use_fp16     = cfg.use_fp16;
    const bool       gpu_obs_f16  = (cfg.backend == BackendType::GPU) && use_fp16;
    const ActionSpec act_spec     = espec.act_spec;
    const uint32_t   B            = cfg.num_envs;
    const uint32_t   B_half       = B / 2u;
    const uint32_t   T            = cfg.bptt_horizon;
    const uint32_t   H            = (cfg.hidden_size + 3u) & ~3u;
    const uint32_t   L            = std::min(cfg.num_layers, MAX_LAYERS);
    const uint32_t   O            = act_spec.actor_out_dim;
    const uint32_t   O_pad        = (O + 3u) & ~3u;
    const uint32_t   act_stride   = act_spec.action_stride();
    const uint32_t   obs_dim      = espec.obs_dim;
    const uint32_t   obs_dim_pad  = (obs_dim + 3u) & ~3u;
    const uint32_t   MB           = B / cfg.num_minibatches;
    const uint32_t   N_mb         = T * MB;
    const uint32_t   steps_per_iter = B * T;
    const uint32_t   total_iters  = static_cast<uint32_t>((cfg.total_steps + steps_per_iter - 1ULL) / steps_per_iter);
    const uint32_t   total_updates_per_iter = cfg.update_epochs * cfg.num_minibatches;
    const uint32_t   num_slots    = cfg.async_mode ? 2u : 1u;
    const size_t     h_elem_bytes = use_fp16 ? sizeof(uint16_t) : sizeof(float);

    if (!cfg.quiet && (espec.type == EnvType::PluginCpu || espec.type == EnvType::PluginGpu)) {
        std::printf("[metalpuffer] Loaded %s plugin '%s': obs_dim=%u | action=%s | agents/env=%u | obs_rms=%s\n",
                    (espec.type == EnvType::PluginCpu) ? "C11 (.dylib)" : "Metal (.metal)",
                    espec.name.c_str(), obs_dim, act_spec.describe().c_str(), K_agents,
                    cfg.use_obs_rms ? "on" : "off");
    }

    // 1. Initialize PufferNet (static UMA arenas)
    const uint32_t rollout_batch = (cfg.backend == BackendType::CPU) ? B_half : B;
    PufferNet net;
    net.init(ctx, obs_dim, H, L, act_spec, rollout_batch, T, MB, cfg.seed, use_fp16, false);

    if (!cfg.load_path.empty()) {
        if (!net.load_checkpoint(cfg.load_path)) return result;
        if (use_fp16) net.sync_weights_to_fp16(ctx);
    }
    const bool use_rms = cfg.use_obs_rms || net.has_obs_rms;
    net.has_obs_rms = use_rms;

    // 2. Register and finalize single static contiguous Rollout Arena
    Arena rollout_arena;
    RolloutSlot slots[2];
    const uint32_t slot_obs_cols = gpu_obs_f16 ? obs_dim_pad : obs_dim;
    const size_t   slot_obs_elem = gpu_obs_f16 ? sizeof(uint16_t) : sizeof(float);

    for (uint32_t s = 0; s < num_slots; ++s) {
        rollout_arena.reg(slots[s].obs,        {T + 1u, B, slot_obs_cols}, slot_obs_elem);
        rollout_arena.reg(slots[s].actions,    {T, B, act_stride},         sizeof(uint32_t));
        rollout_arena.reg(slots[s].logprobs,   {T, B});
        rollout_arena.reg(slots[s].values,     {T, B});
        rollout_arena.reg(slots[s].rewards,    {T, B});
        rollout_arena.reg(slots[s].dones,      {T + 1u, B});
        rollout_arena.reg(slots[s].last_value, {B});
        rollout_arena.reg(slots[s].advantages, {T, B});
        rollout_arena.reg(slots[s].returns,    {T, B});
        rollout_arena.reg(slots[s].h0_saved,   {L, B, H}, h_elem_bytes);
    }

    Tensor h_state, h_boot, policy_rngs, env_states, stats_tensor;
    Tensor cpu_terminals, cpu_truncations;
    Tensor perm_tensor[2];
    Tensor metrics_array[2];
    Tensor mb_actions, mb_logprobs, mb_values, mb_dones, mb_adv, mb_ret;
    Tensor adv_partials, ppo_partials, norm_partials;

    rollout_arena.reg(h_state, {L, B, H}, h_elem_bytes);
    rollout_arena.reg(h_boot,  {L, B, H}, h_elem_bytes);
    rollout_arena.reg_bytes(policy_rngs,  static_cast<size_t>(B) * sizeof(Pcg32));
    rollout_arena.reg_bytes(env_states,   static_cast<size_t>(B) * espec.state_bytes);
    rollout_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf));
    if (cfg.backend == BackendType::CPU) {
        rollout_arena.reg(cpu_terminals,   {B}, sizeof(uint8_t));
        rollout_arena.reg(cpu_truncations, {B}, sizeof(uint8_t));
    }

    for (int k = 0; k < 2; ++k) {
        rollout_arena.reg(perm_tensor[k], {cfg.update_epochs, B}, sizeof(uint32_t));
        rollout_arena.reg_bytes(metrics_array[k], static_cast<size_t>(total_updates_per_iter) * sizeof(PpoMetricsBuf));
    }
    rollout_arena.reg(mb_actions,  {N_mb, act_stride}, sizeof(uint32_t));
    rollout_arena.reg(mb_logprobs, {N_mb});
    rollout_arena.reg(mb_values,   {N_mb});
    rollout_arena.reg(mb_dones,    {N_mb});
    rollout_arena.reg(mb_adv,      {N_mb});
    rollout_arena.reg(mb_ret,      {N_mb});
    rollout_arena.reg(adv_partials,  {64u * 3u});
    rollout_arena.reg(ppo_partials,  {128u * 21u});
    rollout_arena.reg(norm_partials, {128u});

    rollout_arena.finalize(ctx.device, "rollout");

    // Pre-allocate MPSMatrix views for zero-copy obs[0..T] when direct GEMM input is valid
    const size_t step_obs_bytes = static_cast<size_t>(B) * slot_obs_cols * slot_obs_elem;
    const size_t half_obs_bytes = static_cast<size_t>(B_half) * slot_obs_cols * slot_obs_elem;
    const bool gpu_direct_obs   = !use_rms && (gpu_obs_f16 || obs_dim == obs_dim_pad);
    const bool cpu_direct_obs   = !use_fp16 && !use_rms && (obs_dim == obs_dim_pad);

    for (uint32_t s = 0; s < num_slots; ++s) {
        if (cfg.backend == BackendType::GPU && gpu_direct_obs) {
            slots[s].obs_mats_full.resize(T + 1u);
            MPSDataType odt = gpu_obs_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
            for (uint32_t t = 0; t <= T; ++t) {
                slots[s].obs_mats_full[t] = make_mps_matrix(slots[s].obs, B, slot_obs_cols, t * step_obs_bytes, odt);
            }
        } else if (cfg.backend == BackendType::CPU && cpu_direct_obs) {
            slots[s].obs_mats_half[0].resize(T + 1u);
            slots[s].obs_mats_half[1].resize(T + 1u);
            for (uint32_t t = 0; t <= T; ++t) {
                slots[s].obs_mats_half[0][t] = make_mps_matrix(slots[s].obs, B_half, obs_dim, t * step_obs_bytes, MPSDataTypeFloat32);
                slots[s].obs_mats_half[1][t] = make_mps_matrix(slots[s].obs, B_half, obs_dim, t * step_obs_bytes + half_obs_bytes, MPSDataTypeFloat32);
            }
        }
    }

    // Cache all PSOs once
    id<MTLComputePipelineState> pso_copy_f32    = ctx.pso("copy_f32");
    id<MTLComputePipelineState> pso_copy_f16    = ctx.pso("copy_f16");
    id<MTLComputePipelineState> pso_rng_init    = ctx.pso("policy_rng_init");
    id<MTLComputePipelineState> pso_gae         = ctx.pso("gae_compute");
    id<MTLComputePipelineState> pso_g_obs       = ctx.pso(gpu_obs_f16 ? "gather_minibatch_obs_f16"
                                                                      : (use_fp16 ? "gather_minibatch_obs_f32_to_f16"
                                                                                  : "gather_minibatch_obs"));
    id<MTLComputePipelineState> pso_g_scal      = ctx.pso("gather_minibatch_scalars");
    id<MTLComputePipelineState> pso_g_h0        = ctx.pso(use_fp16 ? "gather_minibatch_h0_f16" : "gather_minibatch_h0");
    id<MTLComputePipelineState> pso_adv_p1      = ctx.pso("adv_stats_p1");
    id<MTLComputePipelineState> pso_adv_p2      = ctx.pso("adv_stats_p2");
    id<MTLComputePipelineState> pso_ppo_p1      = ctx.pso(use_fp16 ? "ppo_loss_grad_p1_f16" : "ppo_loss_grad_p1");
    id<MTLComputePipelineState> pso_ppo_fin     = ctx.pso("ppo_loss_metrics_finalize");
    id<MTLComputePipelineState> pso_norm_p1     = ctx.pso("grad_norm_sq_p1");
    id<MTLComputePipelineState> pso_adamw       = ctx.pso(use_fp16 ? "adamw_fused_clip_step_f16" : "adamw_fused_clip_step");

    // 3. Startup initialization (policy RNGs + initial env reset + initial obs_rms seed if enabled)
    {
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            SampleParams sp{};
            sp.B            = B;
            sp.H            = H;
            sp.actor_out_dim = O;
            sp.step_seed_lo = static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFu);
            sp.step_seed_hi = static_cast<uint32_t>(cfg.seed >> 32);
            [enc setBuffer:policy_rngs.buf offset:policy_rngs.offset_bytes atIndex:0];
            [enc setBytes:&sp length:sizeof(sp) atIndex:1];
            dispatch_1d(enc, pso_rng_init, B);

            if (cfg.backend == BackendType::GPU) {
                EnvKernelParams ep{B, obs_dim, obs_dim_pad,
                                   static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFu),
                                   static_cast<uint32_t>(cfg.seed >> 32), act_stride};
                [enc setBuffer:env_states.buf   offset:env_states.offset_bytes   atIndex:0];
                [enc setBuffer:slots[0].obs.buf offset:slots[0].obs.offset_bytes atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                dispatch_1d(enc, lenv.pso_env_init, B);

                if (use_rms && net.rms_count.host_ptr[0] < 1.0f) {
                    net.encode_obs_rms_update(enc, slots[0].obs.buf, slots[0].obs.offset_bytes, B, gpu_obs_f16);
                }
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        if (cfg.backend == BackendType::CPU) {
            init_cpu_envs(lenv, env_states.raw_ptr, slots[0].obs.host_ptr, B, cfg.seed);
            if (use_rms && net.rms_count.host_ptr[0] < 1.0f) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    net.encode_obs_rms_update(enc, slots[0].obs.buf, slots[0].obs.offset_bytes, B, false);
                    [enc endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                }
            }
        }
        for (uint32_t b = 0; b < B; ++b) {
            slots[0].dones.host_ptr[b] = 1.0f;
        }
    }

    Pcg32 host_rng;
    pcg32_seed(&host_rng, cfg.seed ^ 0x9E3779B97F4A7C15ULL, 777ULL);

    auto fill_permutations = [&](uint32_t buf_idx) {
        uint32_t* perm_ptr = perm_tensor[buf_idx].u32_ptr();
        for (uint32_t e = 0; e < cfg.update_epochs; ++e) {
            uint32_t* p = perm_ptr + static_cast<size_t>(e) * B;
            for (uint32_t i = 0; i < B; ++i) p[i] = i;
            for (uint32_t i = B - 1u; i > 0u; --i) {
                uint32_t j = pcg32_bounded(&host_rng, i + 1u);
                std::swap(p[i], p[j]);
            }
        }
    };

    // Helper: prepare GPU rollout obs matrix (zero-copy when direct; normalize/pad when obs_rms or odd FP32 obs_dim)
    auto prep_gpu_obs = [&](id<MTLCommandBuffer> cmd, RolloutSlot& sl, uint32_t t) -> MPSMatrix* {
        if (gpu_direct_obs) return sl.obs_mats_full[t];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bp{B, obs_dim, obs_dim_pad, use_rms ? 1.0f : 0.0f};
        [enc setBuffer:sl.obs.buf          offset:sl.obs.offset_bytes + t * step_obs_bytes atIndex:0];
        [enc setBuffer:net.r_obs_work.buf  offset:net.r_obs_work.offset_bytes              atIndex:1];
        [enc setBuffer:net.rms_mean.buf    offset:net.rms_mean.offset_bytes                atIndex:2];
        [enc setBuffer:net.rms_inv_std.buf offset:net.rms_inv_std.offset_bytes             atIndex:3];
        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
        dispatch_2d(enc, gpu_obs_f16 ? net.pso_norm_obs_f16 : net.pso_norm_obs_f32, obs_dim_pad, B, 32u, 8u);
        [enc endEncoding];
        return net.m_r_obs_work;
    };

    // Helper: prepare CPU rollout obs matrix for a half-batch
    auto prep_cpu_obs = [&](id<MTLCommandBuffer> cmd, RolloutSlot& sl, uint32_t t, uint32_t half) -> MPSMatrix* {
        if (cpu_direct_obs) return sl.obs_mats_half[half][t];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bp{B_half, obs_dim, obs_dim_pad, use_rms ? 1.0f : 0.0f};
        [enc setBuffer:sl.obs.buf          offset:sl.obs.offset_bytes + t * step_obs_bytes + half * half_obs_bytes atIndex:0];
        [enc setBuffer:net.r_obs_work.buf  offset:net.r_obs_work.offset_bytes                                      atIndex:1];
        [enc setBuffer:net.rms_mean.buf    offset:net.rms_mean.offset_bytes                                        atIndex:2];
        [enc setBuffer:net.rms_inv_std.buf offset:net.rms_inv_std.offset_bytes                                     atIndex:3];
        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
        dispatch_2d(enc, use_fp16 ? net.pso_cast_obs : net.pso_norm_obs_f32, obs_dim_pad, B_half, 32u, 8u);
        [enc endEncoding];
        return net.m_r_obs_work;
    };

    // Helper: encode entire T-step GPU rollout + fused heads/sample + bootstrap into ONE MTLCommandBuffer
    const size_t h_layer_stride = static_cast<size_t>(B) * H * h_elem_bytes;
    auto encode_gpu_rollout = [&](id<MTLCommandBuffer> cmd, uint32_t slot_idx, uint32_t prev_slot_idx, bool copy_from_prev) {
        RolloutSlot& sl = slots[slot_idx];
        RolloutSlot& prev_sl = slots[prev_slot_idx];
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (copy_from_prev) {
                uint32_t obs_cnt = B * slot_obs_cols;
                [enc setBuffer:prev_sl.obs.buf offset:prev_sl.obs.offset_bytes + T * step_obs_bytes atIndex:0];
                [enc setBuffer:sl.obs.buf      offset:sl.obs.offset_bytes                           atIndex:1];
                [enc setBytes:&obs_cnt length:sizeof(obs_cnt) atIndex:2];
                dispatch_1d(enc, gpu_obs_f16 ? pso_copy_f16 : pso_copy_f32, obs_cnt);

                uint32_t dn_cnt = B;
                [enc setBuffer:prev_sl.dones.buf offset:prev_sl.dones.offset_bytes + T * B * sizeof(float) atIndex:0];
                [enc setBuffer:sl.dones.buf      offset:sl.dones.offset_bytes                              atIndex:1];
                [enc setBytes:&dn_cnt length:sizeof(dn_cnt) atIndex:2];
                dispatch_1d(enc, pso_copy_f32, dn_cnt);
            }
            uint32_t h_cnt = L * B * H;
            [enc setBuffer:h_state.buf     offset:h_state.offset_bytes     atIndex:0];
            [enc setBuffer:sl.h0_saved.buf offset:sl.h0_saved.offset_bytes atIndex:1];
            [enc setBytes:&h_cnt length:sizeof(h_cnt) atIndex:2];
            dispatch_1d(enc, use_fp16 ? pso_copy_f16 : pso_copy_f32, h_cnt);
            [enc endEncoding];
        }

        const EnvKernelParams ep{B, obs_dim, obs_dim_pad, 0u, 0u, act_stride};

        for (uint32_t t = 0; t < T; ++t) {
            const size_t tb_f32_off      = static_cast<size_t>(t) * B * sizeof(float);
            const size_t tb_act_off      = static_cast<size_t>(t) * B * act_stride * sizeof(uint32_t);
            const size_t next_tb_f32_off = static_cast<size_t>(t + 1u) * B * sizeof(float);

            MPSMatrix* obs_mat = prep_gpu_obs(cmd, sl, t);
            const Tensor* x_final = net.encode_rollout_body(
                cmd,
                obs_mat,
                sl.dones.buf, sl.dones.offset_bytes + tb_f32_off,
                h_state.buf, h_state.offset_bytes, h_layer_stride,
                h_state.buf, h_state.offset_bytes
            );

            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            net.encode_rollout_heads_sample(
                enc, x_final,
                policy_rngs.buf, policy_rngs.offset_bytes,
                sl.actions.buf,  sl.actions.offset_bytes  + tb_act_off,
                sl.logprobs.buf, sl.logprobs.offset_bytes + tb_f32_off,
                sl.values.buf,   sl.values.offset_bytes   + tb_f32_off,
                false
            );

            [enc setBuffer:env_states.buf   offset:env_states.offset_bytes                         atIndex:0];
            [enc setBuffer:sl.actions.buf   offset:sl.actions.offset_bytes + tb_act_off            atIndex:1];
            [enc setBuffer:sl.obs.buf       offset:sl.obs.offset_bytes + (t + 1u) * step_obs_bytes atIndex:2];
            [enc setBuffer:sl.rewards.buf   offset:sl.rewards.offset_bytes + tb_f32_off            atIndex:3];
            [enc setBuffer:sl.dones.buf     offset:sl.dones.offset_bytes + next_tb_f32_off         atIndex:4];
            [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes                       atIndex:5];
            [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            dispatch_1d(enc, lenv.pso_env_step, B);
            [enc endEncoding];
        }

        // Bootstrap value on (obs[T], dones[T]) writing to scratch h_boot
        MPSMatrix* boot_obs_mat = prep_gpu_obs(cmd, sl, T);
        const Tensor* x_boot = net.encode_rollout_body(
            cmd,
            boot_obs_mat,
            sl.dones.buf, sl.dones.offset_bytes + static_cast<size_t>(T) * B * sizeof(float),
            h_state.buf, h_state.offset_bytes, h_layer_stride,
            h_boot.buf,  h_boot.offset_bytes
        );
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            net.encode_rollout_critic_boot(enc, x_boot, sl.last_value.buf, sl.last_value.offset_bytes);
            [enc endEncoding];
        }
    };

    // Helper: CPU Zero-Copy UMA Ping-Pong Rollout (GPU Half A <-> CPU GCD Half B)
    auto run_cpu_pingpong_rollout = [&](uint32_t slot_idx, uint32_t prev_slot_idx, bool copy_from_prev, double& sync_accum_ms) {
        RolloutSlot& sl = slots[slot_idx];
        RolloutSlot& prev_sl = slots[prev_slot_idx];
        if (copy_from_prev) {
            std::memcpy(sl.obs.raw_ptr, reinterpret_cast<uint8_t*>(prev_sl.obs.raw_ptr) + T * step_obs_bytes, step_obs_bytes);
            std::memcpy(sl.dones.host_ptr, prev_sl.dones.host_ptr + static_cast<size_t>(T) * B, static_cast<size_t>(B) * sizeof(float));
        }
        std::memcpy(sl.h0_saved.raw_ptr, h_state.raw_ptr, h_state.byte_size());

        const size_t half_h_bytes = static_cast<size_t>(B_half) * H * h_elem_bytes;

        auto launch_gpu_half = [&](uint32_t t, uint32_t half) -> id<MTLCommandBuffer> {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
            const size_t base_elem = static_cast<size_t>(t) * B + static_cast<size_t>(half) * B_half;

            MPSMatrix* obs_mat = prep_cpu_obs(cmd, sl, t, half);
            const Tensor* x_final = net.encode_rollout_body(
                cmd,
                obs_mat,
                sl.dones.buf, sl.dones.offset_bytes + base_elem * sizeof(float),
                h_state.buf, h_state.offset_bytes + half * half_h_bytes, h_layer_stride,
                h_state.buf, h_state.offset_bytes + half * half_h_bytes
            );
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            net.encode_rollout_heads_sample(
                enc, x_final,
                policy_rngs.buf, policy_rngs.offset_bytes + static_cast<size_t>(half) * B_half * sizeof(Pcg32),
                sl.actions.buf,  sl.actions.offset_bytes  + base_elem * act_stride * sizeof(uint32_t),
                sl.logprobs.buf, sl.logprobs.offset_bytes + base_elem * sizeof(float),
                sl.values.buf,   sl.values.offset_bytes   + base_elem * sizeof(float),
                false
            );
            [enc endEncoding];
            [cmd commit];
            return cmd;
        };

        auto step_half = [&](uint32_t t, uint32_t half) {
            PufferEnv penv{};
            penv.observations   = sl.obs.host_ptr + static_cast<size_t>(t + 1u) * B * obs_dim;
            penv.actions        = sl.actions.i32_ptr() + static_cast<size_t>(t) * B * act_stride;
            penv.actions_f32    = sl.actions.host_ptr  + static_cast<size_t>(t) * B * act_stride;
            penv.rewards        = sl.rewards.host_ptr + static_cast<size_t>(t) * B;
            penv.terminals      = cpu_terminals.u8_ptr();
            penv.truncations    = cpu_truncations.u8_ptr();
            penv.dones_f32      = sl.dones.host_ptr + static_cast<size_t>(t + 1u) * B;
            penv.stats          = stats_tensor.ptr<EpisodeStatsBuf>();
            penv.state          = env_states.raw_ptr;
            penv.num_envs       = B;
            penv.obs_dim        = obs_dim;
            penv.num_actions    = O;
            penv.env_id         = static_cast<uint32_t>(cfg.env);
            penv.action_stride  = act_stride;
            penv.agents_per_env = K_agents;
            step_cpu_slice(lenv, penv, half * B_half, B_half);
        };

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
            if (t + 1u < T) nextA = launch_gpu_half(t + 1u, 0);
            step_half(t, 1);
            if (nextA) {
                double sw2 = now_sec();
                [nextA waitUntilCompleted];
                sync_accum_ms += (now_sec() - sw2) * 1000.0;
            }
        }

        // Bootstrap value for both halves in one command buffer
        id<MTLCommandBuffer> cmdBoot = [ctx.queue commandBufferWithUnretainedReferences];
        for (uint32_t half = 0; half < 2u; ++half) {
            const size_t base_elem = static_cast<size_t>(T) * B + static_cast<size_t>(half) * B_half;
            MPSMatrix* obs_mat = prep_cpu_obs(cmdBoot, sl, T, half);
            const Tensor* x_boot = net.encode_rollout_body(
                cmdBoot,
                obs_mat,
                sl.dones.buf, sl.dones.offset_bytes + base_elem * sizeof(float),
                h_state.buf, h_state.offset_bytes + half * half_h_bytes, h_layer_stride,
                h_boot.buf,  h_boot.offset_bytes  + half * half_h_bytes
            );
            id<MTLComputeCommandEncoder> enc = [cmdBoot computeCommandEncoder];
            net.encode_rollout_critic_boot(enc, x_boot, sl.last_value.buf,
                                           sl.last_value.offset_bytes + static_cast<size_t>(half) * B_half * sizeof(float));
            [enc endEncoding];
        }
        [cmdBoot commit];
        double sw3 = now_sec();
        [cmdBoot waitUntilCompleted];
        sync_accum_ms += (now_sec() - sw3) * 1000.0;
    };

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

    const uint32_t padded_params = net.padded_param_count();
    uint64_t adam_step = 0ULL;
    auto encode_ppo_train = [&](id<MTLCommandBuffer> cmd, uint32_t slot_idx, uint32_t buf_idx, float cur_lr) {
        RolloutSlot& sl = slots[slot_idx];
        const float ppo_grad_scale = use_fp16 ? 1.0f : (1.0f / static_cast<float>(N_mb));
        PpoLossParams pp{};
        pp.N               = N_mb;
        pp.actor_out_dim   = O;
        pp.actor_out_pad   = O_pad;
        pp.normalize_adv   = 1u;
        pp.action_type     = act_spec.action_type;
        pp.action_branches = act_spec.action_branches;
        pp.clip_coef       = cfg.clip_coef;
        pp.vf_coef         = cfg.vf_coef;
        pp.ent_coef        = cfg.ent_coef;
        pp.grad_scale      = ppo_grad_scale;
        for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) pp.branch_sizes[i] = act_spec.branch_sizes[i];

        const Tensor& perm_t = perm_tensor[buf_idx];
        const Tensor& met_t  = metrics_array[buf_idx];

        for (uint32_t e = 0; e < cfg.update_epochs; ++e) {
            const size_t perm_off = perm_t.offset_bytes + static_cast<size_t>(e) * B * sizeof(uint32_t);
            for (uint32_t mbi = 0; mbi < cfg.num_minibatches; ++mbi) {
                adam_step += 1ULL;
                const uint32_t m_idx = e * cfg.num_minibatches + mbi;
                const size_t metrics_off = met_t.offset_bytes + static_cast<size_t>(m_idx) * sizeof(PpoMetricsBuf);
                const GatherParams gp{T, B, MB, obs_dim, obs_dim_pad, H, L, mbi * MB, act_stride, use_rms ? 1u : 0u, 0u, 0u};

                // Stage 1: Gather minibatch (+ inline obs_rms normalization) + Welford advantage stats
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setBuffer:sl.obs.buf          offset:sl.obs.offset_bytes          atIndex:0];
                    [enc setBuffer:perm_t.buf          offset:perm_off                     atIndex:1];
                    [enc setBuffer:net.t_obs.buf       offset:net.t_obs.offset_bytes       atIndex:2];
                    [enc setBuffer:net.rms_mean.buf    offset:net.rms_mean.offset_bytes    atIndex:3];
                    [enc setBuffer:net.rms_inv_std.buf offset:net.rms_inv_std.offset_bytes atIndex:4];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    uint32_t obs_threads = gpu_obs_f16 ? (N_mb * (obs_dim_pad >> 2u)) : (N_mb * obs_dim_pad);
                    dispatch_1d(enc, pso_g_obs, obs_threads);

                    [enc setBuffer:sl.actions.buf    offset:sl.actions.offset_bytes    atIndex:0];
                    [enc setBuffer:sl.logprobs.buf   offset:sl.logprobs.offset_bytes   atIndex:1];
                    [enc setBuffer:sl.values.buf     offset:sl.values.offset_bytes     atIndex:2];
                    [enc setBuffer:sl.dones.buf      offset:sl.dones.offset_bytes      atIndex:3];
                    [enc setBuffer:sl.advantages.buf offset:sl.advantages.offset_bytes atIndex:4];
                    [enc setBuffer:sl.returns.buf    offset:sl.returns.offset_bytes    atIndex:5];
                    [enc setBuffer:perm_t.buf        offset:perm_off                   atIndex:6];
                    [enc setBuffer:mb_actions.buf    offset:mb_actions.offset_bytes    atIndex:7];
                    [enc setBuffer:mb_logprobs.buf   offset:mb_logprobs.offset_bytes   atIndex:8];
                    [enc setBuffer:mb_values.buf     offset:mb_values.offset_bytes     atIndex:9];
                    [enc setBuffer:mb_dones.buf      offset:mb_dones.offset_bytes      atIndex:10];
                    [enc setBuffer:mb_adv.buf        offset:mb_adv.offset_bytes        atIndex:11];
                    [enc setBuffer:mb_ret.buf        offset:mb_ret.offset_bytes        atIndex:12];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:13];
                    dispatch_1d(enc, pso_g_scal, N_mb);

                    [enc setBuffer:sl.h0_saved.buf  offset:sl.h0_saved.offset_bytes  atIndex:0];
                    [enc setBuffer:perm_t.buf       offset:perm_off                  atIndex:1];
                    [enc setBuffer:net.t_h0_all.buf offset:net.t_h0_all.offset_bytes atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    uint32_t h0_threads = use_fp16 ? (L * MB * (H >> 2u)) : (L * MB * H);
                    dispatch_1d(enc, pso_g_h0, h0_threads);

                    [enc setBuffer:mb_adv.buf       offset:mb_adv.offset_bytes       atIndex:0];
                    [enc setBuffer:adv_partials.buf offset:adv_partials.offset_bytes atIndex:1];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                    dispatch_groups(enc, pso_adv_p1, 64u, 256u);

                    [enc setBuffer:adv_partials.buf offset:adv_partials.offset_bytes atIndex:0];
                    [enc setBuffer:met_t.buf        offset:metrics_off               atIndex:1];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                    dispatch_groups(enc, pso_adv_p2, 1u, 64u);
                    [enc endEncoding];
                }

                // Stage 2: PufferNet forward
                net.encode_train_forward(cmd, mb_dones);

                // Stage 3: Unified Fused PPO Loss + Analytical Gradients (+ d_log_std for Continuous)
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setBuffer:net.t_logits.buf   offset:net.t_logits.offset_bytes   atIndex:0];
                    [enc setBuffer:net.t_values.buf   offset:net.t_values.offset_bytes   atIndex:1];
                    [enc setBuffer:mb_actions.buf     offset:mb_actions.offset_bytes     atIndex:2];
                    [enc setBuffer:mb_logprobs.buf    offset:mb_logprobs.offset_bytes    atIndex:3];
                    [enc setBuffer:mb_values.buf      offset:mb_values.offset_bytes      atIndex:4];
                    [enc setBuffer:mb_adv.buf         offset:mb_adv.offset_bytes         atIndex:5];
                    [enc setBuffer:mb_ret.buf         offset:mb_ret.offset_bytes         atIndex:6];
                    [enc setBuffer:met_t.buf          offset:metrics_off                  atIndex:7];
                    [enc setBuffer:net.t_d_logits.buf offset:net.t_d_logits.offset_bytes atIndex:8];
                    [enc setBuffer:net.t_d_values.buf offset:net.t_d_values.offset_bytes atIndex:9];
                    [enc setBuffer:ppo_partials.buf   offset:ppo_partials.offset_bytes   atIndex:10];
                    [enc setBuffer:net.log_std.buf    offset:net.log_std.offset_bytes    atIndex:11];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:12];
                    dispatch_groups(enc, pso_ppo_p1, 128u, 256u);

                    [enc setBuffer:ppo_partials.buf  offset:ppo_partials.offset_bytes  atIndex:0];
                    [enc setBuffer:met_t.buf         offset:metrics_off                atIndex:1];
                    [enc setBuffer:net.d_log_std.buf offset:net.d_log_std.offset_bytes atIndex:2];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                    dispatch_groups(enc, pso_ppo_fin, 1u, 128u);
                    [enc endEncoding];
                }

                // Stage 4: Full Backprop
                net.encode_train_backward(cmd, mb_dones);

                // Stage 5: Single-kernel Global L2 Clip + AdamW (+ inline FP16 weight shadow update)
                {
                    const float beta1 = 0.9f, beta2 = 0.999f;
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

                    if (use_fp16) {
                        [enc setBuffer:net.weights_arena.buf     offset:0 atIndex:0];
                        [enc setBuffer:net.weights_f16_arena.buf offset:0 atIndex:1];
                        [enc setBuffer:net.grads_arena.buf       offset:0 atIndex:2];
                        [enc setBuffer:net.opt_m_arena.buf       offset:0 atIndex:3];
                        [enc setBuffer:net.opt_v_arena.buf       offset:0 atIndex:4];
                        [enc setBuffer:norm_partials.buf         offset:norm_partials.offset_bytes atIndex:5];
                        [enc setBuffer:met_t.buf                 offset:metrics_off atIndex:6];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    } else {
                        [enc setBuffer:net.weights_arena.buf offset:0 atIndex:0];
                        [enc setBuffer:net.grads_arena.buf   offset:0 atIndex:1];
                        [enc setBuffer:net.opt_m_arena.buf   offset:0 atIndex:2];
                        [enc setBuffer:net.opt_v_arena.buf   offset:0 atIndex:3];
                        [enc setBuffer:norm_partials.buf     offset:norm_partials.offset_bytes atIndex:4];
                        [enc setBuffer:met_t.buf             offset:metrics_off atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    }
                    dispatch_1d(enc, pso_adamw, padded_params, 256u);
                    [enc endEncoding];
                }
            }
        }

        // Update online Welford obs_rms AFTER PPO epochs so rollout & train saw identical frozen stats
        if (use_rms) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            net.encode_obs_rms_update(enc, sl.obs.buf, sl.obs.offset_bytes, T * B, gpu_obs_f16);
            [enc endEncoding];
        }
    };

    // 4. Episode Rolling Window
    static constexpr size_t EP_WINDOW = 512;
    float ep_ret_ring[EP_WINDOW];
    float ep_len_ring[EP_WINDOW];
    size_t ep_ring_count = 0, ep_ring_head = 0;
    double ep_ret_sum = 0.0, ep_len_sum = 0.0;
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

    // 5. Launch Dashboard
    Dashboard dash;
    dash.start(cfg);

    RuntimeMetrics m{};
    m.device_name      = ctx.device_name;
    m.env_name         = espec.name;
    m.backend_name     = std::string((cfg.backend == BackendType::GPU) ? "gpu" : "cpu")
                       + (cfg.async_mode ? "-async" : "")
                       + (use_fp16 ? "-fp16" : "-fp32");
    m.num_envs         = B;
    m.hidden_size      = H;
    m.total_params     = net.logical_param_count();
    m.uma_mb           = net.total_arena_mb() + rollout_arena.mb();
    m.target_steps     = cfg.total_steps;
    m.total_iterations = total_iters;

    Env0Snapshot env0{};
    const double t_global_start = now_sec();

    // Prime slot 0 if in --async mode
    if (cfg.async_mode) {
        @autoreleasepool {
            if (cfg.backend == BackendType::GPU) {
                id<MTLCommandBuffer> cmdR = [ctx.queue commandBufferWithUnretainedReferences];
                encode_gpu_rollout(cmdR, 0u, 0u, false);
                encode_gae(cmdR, 0u);
                [cmdR commit];
                [cmdR waitUntilCompleted];
            } else {
                double dummy_sync = 0.0;
                run_cpu_pingpong_rollout(0u, 0u, false, dummy_sync);
                id<MTLCommandBuffer> cmdG = [ctx.queue commandBufferWithUnretainedReferences];
                encode_gae(cmdG, 0u);
                [cmdG commit];
                [cmdG waitUntilCompleted];
            }
        }
    }

    // 6. Main Training Hot Loop (ZERO dynamic heap or GPU buffer allocations!)
    double ema_rollout_ms = 0.0, ema_gae_ms = 0.0, ema_train_ms = 0.0, ema_sync_ms = 0.0;
    bool ema_init = false;

    auto finish_iter_metrics = [&](uint32_t finished_it, uint32_t buf_idx, float lr_used,
                                   double r_ms, double g_ms, double t_ms, double s_ms, bool is_last) {
        if (!ema_init) {
            ema_rollout_ms = r_ms; ema_gae_ms = g_ms; ema_train_ms = t_ms; ema_sync_ms = s_ms;
            ema_init = true;
        } else {
            const double alpha = 0.15;
            ema_rollout_ms = (1.0 - alpha) * ema_rollout_ms + alpha * r_ms;
            ema_gae_ms     = (1.0 - alpha) * ema_gae_ms     + alpha * g_ms;
            ema_train_ms   = (1.0 - alpha) * ema_train_ms   + alpha * t_ms;
            ema_sync_ms    = (1.0 - alpha) * ema_sync_ms    + alpha * s_ms;
        }

        const PpoMetricsBuf* mb_m = metrics_array[buf_idx].ptr<PpoMetricsBuf>();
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

        m.iteration      = finished_it + 1u;
        m.total_steps    = static_cast<uint64_t>(finished_it + 1u) * steps_per_iter;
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
        m.lr             = lr_used;
        if (nan_seen) m.had_nan = true;

        if (ep_ring_count >= 16 && m.ep_return > result.peak_ep_return) {
            result.peak_ep_return = m.ep_return;
        }
        capture_env0(espec, env_states.raw_ptr, env0);
        dash.update(m, env0, is_last);
    };

    if (cfg.backend == BackendType::GPU && !cfg.async_mode) {
        id<MTLCommandBuffer> prevRoll  = nil;
        id<MTLCommandBuffer> prevGae   = nil;
        id<MTLCommandBuffer> prevTrain = nil;
        uint32_t prev_it  = 0;
        uint32_t prev_buf = 0;
        float    prev_lr  = cfg.lr;
        double   prev_end_wall = t_global_start;

        for (uint32_t it = 0; it < total_iters; ++it) {
            id<MTLCommandBuffer> curRoll  = nil;
            id<MTLCommandBuffer> curGae   = nil;
            id<MTLCommandBuffer> curTrain = nil;
            const uint32_t buf_idx = it & 1u;
            const float frac = 1.0f - static_cast<float>(it) / static_cast<float>(std::max(1u, total_iters));
            const float cur_lr = cfg.anneal_lr ? std::max(cfg.lr * frac, cfg.lr * 0.02f) : cfg.lr;

            @autoreleasepool {
                fill_permutations(buf_idx);

                curRoll = [ctx.queue commandBufferWithUnretainedReferences];
                encode_gpu_rollout(curRoll, 0u, 0u, it > 0u);
                [curRoll commit];

                curGae = [ctx.queue commandBufferWithUnretainedReferences];
                encode_gae(curGae, 0u);
                [curGae commit];

                curTrain = [ctx.queue commandBufferWithUnretainedReferences];
                encode_ppo_train(curTrain, 0u, buf_idx, cur_lr);
                [curTrain commit];

                if (prevTrain) {
                    [prevTrain waitUntilCompleted];
                    double now_w = now_sec();
                    double r_ms = (prevRoll.GPUEndTime  - prevRoll.GPUStartTime)  * 1000.0;
                    double g_ms = (prevGae.GPUEndTime   - prevGae.GPUStartTime)   * 1000.0;
                    double t_ms = (prevTrain.GPUEndTime - prevTrain.GPUStartTime) * 1000.0;
                    double wall_ms = (now_w - prev_end_wall) * 1000.0;
                    double s_ms = std::max(0.0, wall_ms - (r_ms + g_ms + t_ms));
                    prev_end_wall = now_w;
                    finish_iter_metrics(prev_it, prev_buf, prev_lr, r_ms, g_ms, t_ms, s_ms, false);
                }
            }

            prevRoll  = curRoll;
            prevGae   = curGae;
            prevTrain = curTrain;
            prev_it   = it;
            prev_buf  = buf_idx;
            prev_lr   = cur_lr;

            if (m.had_nan) {
                std::fprintf(stderr, "\n[metalpuffer] ERROR: NaN detected at iteration %u!\n", it);
                break;
            }
        }
        if (prevTrain) {
            [prevTrain waitUntilCompleted];
            double now_w = now_sec();
            double r_ms = (prevRoll.GPUEndTime  - prevRoll.GPUStartTime)  * 1000.0;
            double g_ms = (prevGae.GPUEndTime   - prevGae.GPUStartTime)   * 1000.0;
            double t_ms = (prevTrain.GPUEndTime - prevTrain.GPUStartTime) * 1000.0;
            double wall_ms = (now_w - prev_end_wall) * 1000.0;
            double s_ms = std::max(0.0, wall_ms - (r_ms + g_ms + t_ms));
            finish_iter_metrics(prev_it, prev_buf, prev_lr, r_ms, g_ms, t_ms, s_ms, true);
        }
    } else {
        for (uint32_t it = 0; it < total_iters; ++it) {
            @autoreleasepool {
                const uint32_t buf_idx = it & 1u;
                const float frac = 1.0f - static_cast<float>(it) / static_cast<float>(std::max(1u, total_iters));
                const float cur_lr = cfg.anneal_lr ? std::max(cfg.lr * frac, cfg.lr * 0.02f) : cfg.lr;
                double iter_rollout_ms = 0.0, iter_gae_ms = 0.0, iter_train_ms = 0.0, iter_sync_ms = 0.0;
                const double t_iter_start = now_sec();

                fill_permutations(buf_idx);

                if (!cfg.async_mode) {
                    double r0 = now_sec();
                    run_cpu_pingpong_rollout(0u, 0u, it > 0u, iter_sync_ms);
                    iter_rollout_ms = (now_sec() - r0) * 1000.0;

                    id<MTLCommandBuffer> cmdGae = [ctx.queue commandBufferWithUnretainedReferences];
                    encode_gae(cmdGae, 0u);
                    [cmdGae commit];

                    id<MTLCommandBuffer> cmdTrain = [ctx.queue commandBufferWithUnretainedReferences];
                    encode_ppo_train(cmdTrain, 0u, buf_idx, cur_lr);
                    [cmdTrain commit];

                    double sw0 = now_sec();
                    [cmdTrain waitUntilCompleted];
                    iter_gae_ms   = (cmdGae.GPUEndTime   - cmdGae.GPUStartTime)   * 1000.0;
                    iter_train_ms = (cmdTrain.GPUEndTime - cmdTrain.GPUStartTime) * 1000.0;
                    iter_sync_ms += std::max(0.0, (now_sec() - sw0) * 1000.0 - (iter_gae_ms + iter_train_ms));
                } else {
                    const uint32_t train_slot = it & 1u;
                    const uint32_t roll_slot  = (it + 1u) & 1u;
                    if (cfg.backend == BackendType::GPU) {
                        id<MTLCommandBuffer> cmdTrain = [ctx.queue commandBufferWithUnretainedReferences];
                        encode_ppo_train(cmdTrain, train_slot, buf_idx, cur_lr);
                        [cmdTrain commit];

                        id<MTLCommandBuffer> cmdRoll = [ctx.queue commandBufferWithUnretainedReferences];
                        encode_gpu_rollout(cmdRoll, roll_slot, train_slot, true);
                        [cmdRoll commit];

                        id<MTLCommandBuffer> cmdGae = [ctx.queue commandBufferWithUnretainedReferences];
                        encode_gae(cmdGae, roll_slot);
                        [cmdGae commit];

                        [cmdGae waitUntilCompleted];
                        double wall_ms = (now_sec() - t_iter_start) * 1000.0;
                        iter_train_ms   = (cmdTrain.GPUEndTime - cmdTrain.GPUStartTime) * 1000.0;
                        iter_rollout_ms = (cmdRoll.GPUEndTime  - cmdRoll.GPUStartTime)  * 1000.0;
                        iter_gae_ms     = (cmdGae.GPUEndTime   - cmdGae.GPUStartTime)   * 1000.0;
                        iter_sync_ms    = std::max(0.0, wall_ms - (iter_train_ms + iter_rollout_ms + iter_gae_ms));
                    } else {
                        id<MTLCommandBuffer> cmdTrain = [ctx.queue commandBufferWithUnretainedReferences];
                        encode_ppo_train(cmdTrain, train_slot, buf_idx, cur_lr);
                        [cmdTrain commit];

                        double r0 = now_sec();
                        run_cpu_pingpong_rollout(roll_slot, train_slot, true, iter_sync_ms);
                        iter_rollout_ms = (now_sec() - r0) * 1000.0;

                        id<MTLCommandBuffer> cmdGae = [ctx.queue commandBufferWithUnretainedReferences];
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

                finish_iter_metrics(it, buf_idx, cur_lr, iter_rollout_ms, iter_gae_ms, iter_train_ms, iter_sync_ms, (it + 1u == total_iters));
                if (m.had_nan) {
                    std::fprintf(stderr, "\n[metalpuffer] ERROR: NaN detected at iteration %u!\n", it + 1u);
                    break;
                }
            }
        }
    }

    dash.stop();

    if (espec.type == EnvType::PluginCpu && lenv.cpu_plugin.fn_close) {
        lenv.cpu_plugin.fn_close(env_states.raw_ptr, B);
    }

    if (!cfg.save_path.empty()) {
        if (net.save_checkpoint(cfg.save_path) && !cfg.quiet) {
            std::printf("[metalpuffer] Saved checkpoint to %s (%.2f MB%s)\n",
                        cfg.save_path.c_str(), net.weights_arena.mb(),
                        net.has_obs_rms ? " + obs_rms" : "");
        }
    }
    if (!cfg.export_infer_path.empty()) {
        if (net.export_infer(cfg.export_infer_path) && !cfg.quiet) {
            std::printf("[metalpuffer] Exported standalone inference weights to %s\n",
                        cfg.export_infer_path.c_str());
        }
    }

    result.final_metrics = m;
    result.success = !m.had_nan;
    return result;
}

// ============================================================================
// Sub-Second Policy Evaluator (--eval <ckpt> [--episodes N] [--deterministic|--stochastic])
// ============================================================================
EvalResult run_ppo_eval(const MetalCtx& ctx, const EngineConfig& cfg_in) {
    EvalResult res{};
    EngineConfig cfg = cfg_in;

    LoadedEnv lenv;
    if (!lenv.load(ctx, cfg)) return res;
    const EnvSpec& espec = lenv.espec;

    if (cfg.load_path.empty()) {
        std::fprintf(stderr, "[metalpuffer] ERROR: --eval requires --load <checkpoint>\n");
        return res;
    }

    CheckpointHeader hdr{};
    if (!PufferNet::peek_checkpoint(cfg.load_path, hdr)) {
        std::fprintf(stderr, "[metalpuffer] ERROR: cannot read v4 checkpoint header from '%s'\n", cfg.load_path.c_str());
        return res;
    }
    cfg.hidden_size = hdr.hidden_size;
    cfg.num_layers  = hdr.num_layers;

    const uint32_t K_agents = std::max(1u, espec.agents_per_env);
    const uint32_t b_align  = (cfg.backend == BackendType::CPU) ? (2u * K_agents) : K_agents;
    const uint32_t B        = align_num_envs(std::min(cfg.num_envs, std::max(64u, cfg.eval_episodes * K_agents)), b_align);
    const uint32_t B_half   = B / 2u;
    const bool     use_fp16 = cfg.use_fp16;
    const bool     gpu_obs_f16 = (cfg.backend == BackendType::GPU) && use_fp16;
    const ActionSpec act_spec  = espec.act_spec;
    const uint32_t O           = act_spec.actor_out_dim;
    const uint32_t act_stride  = act_spec.action_stride();
    const uint32_t obs_dim     = espec.obs_dim;
    const uint32_t obs_dim_pad = (obs_dim + 3u) & ~3u;
    const uint32_t H           = (cfg.hidden_size + 3u) & ~3u;
    const uint32_t L           = std::min(cfg.num_layers, MAX_LAYERS);
    const size_t   h_elem_bytes = use_fp16 ? sizeof(uint16_t) : sizeof(float);

    const uint32_t rollout_batch = (cfg.backend == BackendType::CPU) ? B_half : B;
    PufferNet net;
    net.init(ctx, obs_dim, H, L, act_spec, rollout_batch, 0u, 0u, cfg.seed, use_fp16, false);
    if (!net.load_checkpoint(cfg.load_path)) return res;
    if (use_fp16) net.sync_weights_to_fp16(ctx);
    const bool use_rms = net.has_obs_rms;

    Arena eval_arena;
    const uint32_t obs_cols = gpu_obs_f16 ? obs_dim_pad : obs_dim;
    const size_t   obs_elem = gpu_obs_f16 ? sizeof(uint16_t) : sizeof(float);
    Tensor obs_buf, act_buf, lp_buf, val_buf, rew_buf, done_buf, h_state, rng_buf, env_states, stats_tensor;
    Tensor cpu_term, cpu_trunc;

    eval_arena.reg(obs_buf,  {B, obs_cols},   obs_elem);
    eval_arena.reg(act_buf,  {B, act_stride}, sizeof(uint32_t));
    eval_arena.reg(lp_buf,   {B});
    eval_arena.reg(val_buf,  {B});
    eval_arena.reg(rew_buf,  {B});
    eval_arena.reg(done_buf, {B});
    eval_arena.reg(h_state,  {L, B, H}, h_elem_bytes);
    eval_arena.reg_bytes(rng_buf,      static_cast<size_t>(B) * sizeof(Pcg32));
    eval_arena.reg_bytes(env_states,   static_cast<size_t>(B) * espec.state_bytes);
    eval_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf));
    if (cfg.backend == BackendType::CPU) {
        eval_arena.reg(cpu_term,  {B}, sizeof(uint8_t));
        eval_arena.reg(cpu_trunc, {B}, sizeof(uint8_t));
    }
    eval_arena.finalize(ctx.device, "eval");

    const size_t half_obs_bytes = static_cast<size_t>(B_half) * obs_cols * obs_elem;
    const size_t h_layer_stride = static_cast<size_t>(B) * H * h_elem_bytes;
    const size_t half_h_bytes   = static_cast<size_t>(B_half) * H * h_elem_bytes;
    const bool gpu_direct_obs   = !use_rms && (gpu_obs_f16 || obs_dim == obs_dim_pad);
    const bool cpu_direct_obs   = !use_fp16 && !use_rms && (obs_dim == obs_dim_pad);

    MPSMatrix* m_gpu_obs = gpu_direct_obs
        ? make_mps_matrix(obs_buf, B, obs_cols, 0, gpu_obs_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32)
        : nil;
    MPSMatrix* m_cpu_obs[2] = {nil, nil};
    if (cfg.backend == BackendType::CPU && cpu_direct_obs) {
        m_cpu_obs[0] = make_mps_matrix(obs_buf, B_half, obs_dim, 0,              MPSDataTypeFloat32);
        m_cpu_obs[1] = make_mps_matrix(obs_buf, B_half, obs_dim, half_obs_bytes, MPSDataTypeFloat32);
    }

    // Init RNGs & envs
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        SampleParams sp{};
        sp.B = B; sp.H = H; sp.actor_out_dim = O;
        sp.step_seed_lo = static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFu);
        sp.step_seed_hi = static_cast<uint32_t>(cfg.seed >> 32);
        [enc setBuffer:rng_buf.buf offset:rng_buf.offset_bytes atIndex:0];
        [enc setBytes:&sp length:sizeof(sp) atIndex:1];
        dispatch_1d(enc, ctx.pso("policy_rng_init"), B);

        if (cfg.backend == BackendType::GPU) {
            EnvKernelParams ep{B, obs_dim, obs_dim_pad,
                               static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFu),
                               static_cast<uint32_t>(cfg.seed >> 32), act_stride};
            [enc setBuffer:env_states.buf offset:env_states.offset_bytes atIndex:0];
            [enc setBuffer:obs_buf.buf    offset:obs_buf.offset_bytes    atIndex:1];
            [enc setBytes:&ep length:sizeof(ep) atIndex:2];
            dispatch_1d(enc, lenv.pso_env_init, B);
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
    if (cfg.backend == BackendType::CPU) {
        init_cpu_envs(lenv, env_states.raw_ptr, obs_buf.host_ptr, B, cfg.seed);
    }
    for (uint32_t b = 0; b < B; ++b) done_buf.host_ptr[b] = 1.0f;

    std::vector<double> ep_rets;
    std::vector<double> ep_lens;
    ep_rets.reserve(cfg.eval_episodes + 256);
    ep_lens.reserve(cfg.eval_episodes + 256);
    uint32_t last_idx = 0;
    const uint32_t chunk_steps = 32u;
    const uint64_t max_steps = std::max<uint64_t>(5000000ULL, static_cast<uint64_t>(cfg.eval_episodes) * 2048ULL);
    uint64_t total_steps = 0;

    const double t0 = now_sec();
    const EnvKernelParams ep{B, obs_dim, obs_dim_pad, 0u, 0u, act_stride};

    while (ep_rets.size() < cfg.eval_episodes && total_steps < max_steps) {
        @autoreleasepool {
            if (cfg.backend == BackendType::GPU) {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
                for (uint32_t st = 0; st < chunk_steps; ++st) {
                    MPSMatrix* omat = m_gpu_obs;
                    if (!gpu_direct_obs) {
                        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                        BiasActParams bp{B, obs_dim, obs_dim_pad, use_rms ? 1.0f : 0.0f};
                        [enc setBuffer:obs_buf.buf         offset:obs_buf.offset_bytes         atIndex:0];
                        [enc setBuffer:net.r_obs_work.buf  offset:net.r_obs_work.offset_bytes  atIndex:1];
                        [enc setBuffer:net.rms_mean.buf    offset:net.rms_mean.offset_bytes    atIndex:2];
                        [enc setBuffer:net.rms_inv_std.buf offset:net.rms_inv_std.offset_bytes atIndex:3];
                        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                        dispatch_2d(enc, gpu_obs_f16 ? net.pso_norm_obs_f16 : net.pso_norm_obs_f32, obs_dim_pad, B, 32u, 8u);
                        [enc endEncoding];
                        omat = net.m_r_obs_work;
                    }
                    const Tensor* xf = net.encode_rollout_body(
                        cmd, omat,
                        done_buf.buf, done_buf.offset_bytes,
                        h_state.buf, h_state.offset_bytes, h_layer_stride,
                        h_state.buf, h_state.offset_bytes
                    );
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    net.encode_rollout_heads_sample(
                        enc, xf,
                        rng_buf.buf, rng_buf.offset_bytes,
                        act_buf.buf, act_buf.offset_bytes,
                        lp_buf.buf,  lp_buf.offset_bytes,
                        val_buf.buf, val_buf.offset_bytes,
                        cfg.eval_deterministic
                    );
                    [enc setBuffer:env_states.buf   offset:env_states.offset_bytes   atIndex:0];
                    [enc setBuffer:act_buf.buf      offset:act_buf.offset_bytes      atIndex:1];
                    [enc setBuffer:obs_buf.buf      offset:obs_buf.offset_bytes      atIndex:2];
                    [enc setBuffer:rew_buf.buf      offset:rew_buf.offset_bytes      atIndex:3];
                    [enc setBuffer:done_buf.buf     offset:done_buf.offset_bytes     atIndex:4];
                    [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes atIndex:5];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                    dispatch_1d(enc, lenv.pso_env_step, B);
                    [enc endEncoding];
                }
                [cmd commit];
                [cmd waitUntilCompleted];
                total_steps += static_cast<uint64_t>(B) * chunk_steps;
            } else {
                auto launch_half = [&](uint32_t half) -> id<MTLCommandBuffer> {
                    id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
                    MPSMatrix* omat = m_cpu_obs[half];
                    if (!cpu_direct_obs) {
                        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                        BiasActParams bp{B_half, obs_dim, obs_dim_pad, use_rms ? 1.0f : 0.0f};
                        [enc setBuffer:obs_buf.buf         offset:obs_buf.offset_bytes + half * half_obs_bytes atIndex:0];
                        [enc setBuffer:net.r_obs_work.buf  offset:net.r_obs_work.offset_bytes                  atIndex:1];
                        [enc setBuffer:net.rms_mean.buf    offset:net.rms_mean.offset_bytes                    atIndex:2];
                        [enc setBuffer:net.rms_inv_std.buf offset:net.rms_inv_std.offset_bytes                 atIndex:3];
                        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                        dispatch_2d(enc, use_fp16 ? net.pso_cast_obs : net.pso_norm_obs_f32, obs_dim_pad, B_half, 32u, 8u);
                        [enc endEncoding];
                        omat = net.m_r_obs_work;
                    }
                    const Tensor* xf = net.encode_rollout_body(
                        cmd, omat,
                        done_buf.buf, done_buf.offset_bytes + static_cast<size_t>(half) * B_half * sizeof(float),
                        h_state.buf,  h_state.offset_bytes + half * half_h_bytes, h_layer_stride,
                        h_state.buf,  h_state.offset_bytes + half * half_h_bytes
                    );
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    net.encode_rollout_heads_sample(
                        enc, xf,
                        rng_buf.buf, rng_buf.offset_bytes + static_cast<size_t>(half) * B_half * sizeof(Pcg32),
                        act_buf.buf, act_buf.offset_bytes + static_cast<size_t>(half) * B_half * act_stride * sizeof(uint32_t),
                        lp_buf.buf,  lp_buf.offset_bytes  + static_cast<size_t>(half) * B_half * sizeof(float),
                        val_buf.buf, val_buf.offset_bytes + static_cast<size_t>(half) * B_half * sizeof(float),
                        cfg.eval_deterministic
                    );
                    [enc endEncoding];
                    [cmd commit];
                    return cmd;
                };
                PufferEnv penv{};
                penv.observations   = obs_buf.host_ptr;
                penv.actions        = act_buf.i32_ptr();
                penv.actions_f32    = act_buf.host_ptr;
                penv.rewards        = rew_buf.host_ptr;
                penv.terminals      = cpu_term.u8_ptr();
                penv.truncations    = cpu_trunc.u8_ptr();
                penv.dones_f32      = done_buf.host_ptr;
                penv.stats          = stats_tensor.ptr<EpisodeStatsBuf>();
                penv.state          = env_states.raw_ptr;
                penv.num_envs       = B;
                penv.obs_dim        = obs_dim;
                penv.num_actions    = O;
                penv.env_id         = static_cast<uint32_t>(cfg.env);
                penv.action_stride  = act_stride;
                penv.agents_per_env = K_agents;

                id<MTLCommandBuffer> cA = launch_half(0);
                [cA waitUntilCompleted];
                for (uint32_t st = 0; st < chunk_steps; ++st) {
                    id<MTLCommandBuffer> cB = launch_half(1);
                    step_cpu_slice(lenv, penv, 0u, B_half);
                    [cB waitUntilCompleted];
                    id<MTLCommandBuffer> nextA = (st + 1u < chunk_steps) ? launch_half(0) : nil;
                    step_cpu_slice(lenv, penv, B_half, B_half);
                    if (nextA) [nextA waitUntilCompleted];
                }
                total_steps += static_cast<uint64_t>(B) * chunk_steps;
            }
        }

        EpisodeStatsBuf* sb = stats_tensor.ptr<EpisodeStatsBuf>();
        uint32_t cur = __atomic_load_n(&sb->write_idx, __ATOMIC_RELAXED);
        uint32_t delta = cur - last_idx;
        if (delta > 0u) {
            uint32_t to_read = std::min(delta, STATS_RING_SIZE);
            uint32_t start_idx = cur - to_read;
            for (uint32_t k = 0; k < to_read; ++k) {
                uint32_t slot = (start_idx + k) & STATS_RING_MASK;
                ep_rets.push_back(static_cast<double>(sb->returns[slot]));
                ep_lens.push_back(static_cast<double>(sb->lengths[slot]));
            }
            last_idx = cur;
        }
    }

    if (espec.type == EnvType::PluginCpu && lenv.cpu_plugin.fn_close) {
        lenv.cpu_plugin.fn_close(env_states.raw_ptr, B);
    }

    const double elapsed = now_sec() - t0;
    const size_t n_eps = std::min(ep_rets.size(), static_cast<size_t>(cfg.eval_episodes));
    res.episodes    = n_eps;
    res.total_steps = total_steps;
    res.elapsed_sec = elapsed;
    res.eval_sps    = (elapsed > 1e-6) ? (static_cast<double>(total_steps) / elapsed) : 0.0;

    if (n_eps > 0) {
        double sum_r = 0.0, sum_l = 0.0;
        double min_r = ep_rets[0], max_r = ep_rets[0];
        for (size_t i = 0; i < n_eps; ++i) {
            sum_r += ep_rets[i];
            sum_l += ep_lens[i];
            min_r = std::min(min_r, ep_rets[i]);
            max_r = std::max(max_r, ep_rets[i]);
        }
        double mean_r = sum_r / static_cast<double>(n_eps);
        double var_r = 0.0;
        for (size_t i = 0; i < n_eps; ++i) {
            double d = ep_rets[i] - mean_r;
            var_r += d * d;
        }
        res.mean_return = mean_r;
        res.std_return  = std::sqrt(var_r / static_cast<double>(n_eps));
        res.min_return  = min_r;
        res.max_return  = max_r;
        res.mean_length = sum_l / static_cast<double>(n_eps);
        res.success     = true;
    }

    std::printf("\n[metalpuffer] Eval %s (%s, %s, %s%s): %llu episodes in %.3fs (%.0f SPS)\n"
                "  return = %.3f +/- %.3f  [min=%.3f, max=%.3f]  |  mean_len = %.1f\n",
                espec.name.c_str(),
                (cfg.backend == BackendType::GPU) ? "gpu" : "cpu",
                cfg.eval_deterministic ? "deterministic" : "stochastic",
                use_fp16 ? "fp16" : "fp32",
                use_rms ? "+obs_rms" : "",
                static_cast<unsigned long long>(res.episodes),
                res.elapsed_sec, res.eval_sps,
                res.mean_return, res.std_return, res.min_return, res.max_return, res.mean_length);
    return res;
}

} // namespace mp
