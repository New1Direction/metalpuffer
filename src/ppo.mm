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
    Tensor masks;      // [T+1, B, has_mask ? O : 1] uint8
    Tensor actions;    // [T, B, action_stride] uint32 (int32 or float bits)
    Tensor logprobs;   // [T, B] float
    Tensor values;     // [T, B] float
    Tensor rewards;    // [T, B] float
    Tensor dones;      // [T+1, B] float
    Tensor last_value; // [B] float
    Tensor advantages; // [T, B] float
    Tensor returns;    // [T, B] float
    Tensor h0_saved;   // [L, B, H] (half in fp16, float in fp32)

    std::vector<MPSMatrix*> obs_mats_full;    // GPU non-self-play direct: [T + 1]
    std::vector<MPSMatrix*> obs_mats_half[2]; // CPU direct or GPU self-play halves: [T + 1]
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

static void init_cpu_envs(const LoadedEnv& lenv, void* states, float* obs0, uint8_t* mask0, uint32_t B, uint64_t seed) {
    if (lenv.espec.type == EnvType::PluginCpu) {
        lenv.cpu_plugin.fn_init(states, obs0, mask0, B, seed);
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

// Pre-allocated PFSP Opponent Pool for Native Self-Play (ZERO hot-loop heap allocs)
struct OpponentSnapshot {
    std::vector<uint8_t> weights;
    std::vector<float>   rms_mean;
    std::vector<float>   rms_inv_std;
    bool                 has_rms = false;
    float                elo     = 1000.0f;
    double               wr_ema  = 0.5;
    uint32_t             matches = 0;
    uint32_t             iter_id = 0;
};

struct SelfPlayPool {
    std::vector<OpponentSnapshot> slots;
    uint32_t count    = 0;
    uint32_t next_rep = 1; // slot 0 stays pinned as the Elo 1000 anchor!
    float    learner_elo = 1000.0f;

    void init(uint32_t max_pool, size_t weight_bytes, uint32_t obs_dim) {
        max_pool = std::max(2u, max_pool);
        slots.resize(max_pool);
        for (auto& s : slots) {
            s.weights.resize(weight_bytes);
            s.rms_mean.resize(obs_dim, 0.0f);
            s.rms_inv_std.resize(obs_dim, 1.0f);
        }
        count = 0;
        next_rep = 1;
        learner_elo = 1000.0f;
    }

    void snapshot(const PufferNet& net, uint32_t iter_id) {
        uint32_t idx = (count < slots.size()) ? count++ : next_rep;
        if (idx >= slots.size()) {
            idx = 1;
        }
        if (count >= slots.size()) {
            next_rep = (idx + 1u < slots.size()) ? (idx + 1u) : 1u;
        }
        auto& dst = slots[idx];
        std::memcpy(dst.weights.data(), net.weights_arena.buf.contents, dst.weights.size());
        dst.has_rms = net.has_obs_rms;
        if (net.has_obs_rms) {
            std::memcpy(dst.rms_mean.data(),    net.rms_mean.host_ptr,    dst.rms_mean.size() * sizeof(float));
            std::memcpy(dst.rms_inv_std.data(), net.rms_inv_std.host_ptr, dst.rms_inv_std.size() * sizeof(float));
        }
        dst.elo     = learner_elo;
        dst.wr_ema  = 0.5;
        dst.matches = 0;
        dst.iter_id = iter_id;
    }

    uint32_t sample_opponent(Pcg32* rng) const {
        if (count <= 1u) return 0u;
        // 25% latest snapshot for sharp mirror play, 75% PFSP-weighted history
        if (pcg32_uniform(rng) < 0.25f) return count - 1u;
        double total_w = 0.0;
        double weights[64];
        uint32_t n = std::min<uint32_t>(count, 64u);
        for (uint32_t i = 0; i < n; ++i) {
            double hardness = std::clamp(1.0 - slots[i].wr_ema, 0.0, 1.0);
            weights[i] = hardness * hardness + 0.15;
            total_w += weights[i];
        }
        double u = static_cast<double>(pcg32_uniform(rng)) * total_w;
        double acc = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            acc += weights[i];
            if (u <= acc) return i;
        }
        return n - 1u;
    }

    void load_into(uint32_t idx, PufferNet& opp_net) const {
        const auto& src = slots[idx];
        std::memcpy(opp_net.weights_arena.buf.contents, src.weights.data(), src.weights.size());
        opp_net.has_obs_rms = src.has_rms;
        if (src.has_rms) {
            std::memcpy(opp_net.rms_mean.host_ptr,    src.rms_mean.data(),    src.rms_mean.size() * sizeof(float));
            std::memcpy(opp_net.rms_inv_std.host_ptr, src.rms_inv_std.data(), src.rms_inv_std.size() * sizeof(float));
        }
    }

    void record_batch_result(uint32_t opp_idx, double win_rate, uint32_t num_eps) {
        if (num_eps < 4u || opp_idx >= count) return;
        double expected = 1.0 / (1.0 + std::pow(10.0, (static_cast<double>(slots[opp_idx].elo) - static_cast<double>(learner_elo)) / 400.0));
        double k_eff = std::min(24.0, 2.0 * std::sqrt(static_cast<double>(num_eps)));
        learner_elo = static_cast<float>(static_cast<double>(learner_elo) + k_eff * (win_rate - expected));
        auto& opp = slots[opp_idx];
        opp.wr_ema = (opp.matches == 0u) ? win_rate : (0.7 * opp.wr_ema + 0.3 * win_rate);
        opp.matches += num_eps;
    }
};

} // namespace

// ============================================================================
// PPO Training Engine (GPU Single-CmdBuf, CPU UMA Ping-Pong, Self-Play League)
// ============================================================================
TrainResult run_ppo_training(const MetalCtx& ctx, const EngineConfig& cfg_in) {
    TrainResult result{};
    EngineConfig cfg = cfg_in;

    LoadedEnv lenv;
    if (!lenv.load(ctx, cfg)) return result;
    const EnvSpec& espec = lenv.espec;

    if (cfg.self_play && espec.agents_per_env != 2u) {
        std::fprintf(stderr, "[metalpuffer] ERROR: --self-play requires a 2-agent environment (agents_per_env=2), got %u\n",
                     espec.agents_per_env);
        return result;
    }
    if (cfg.self_play && cfg.async_mode) {
        std::fprintf(stderr, "[metalpuffer] WARNING: --self-play uses synchronous Elo updates; disabling --async\n");
        cfg.async_mode = false;
    }

    const uint32_t K_agents = std::max(1u, espec.agents_per_env);
    const uint32_t b_align  = (cfg.backend == BackendType::CPU || cfg.self_play) ? (2u * K_agents) : K_agents;
    cfg.num_envs = align_num_envs(cfg.num_envs, b_align);

    const bool       self_play    = cfg.self_play;
    const bool       has_mask     = espec.has_action_mask;
    const bool       use_fp16     = cfg.use_fp16;
    const bool       gpu_obs_f16  = (cfg.backend == BackendType::GPU) && use_fp16;
    const ActionSpec act_spec     = espec.act_spec;
    const uint32_t   B            = cfg.num_envs;          // total agent slots
    const uint32_t   B_half       = B / 2u;                // CPU ping-pong half OR self-play matches M
    const uint32_t   B_train      = self_play ? B_half : B;// number of learner trajectories
    if (cfg.num_minibatches == 0) cfg.num_minibatches = 1;
    if (B_train < cfg.num_minibatches) cfg.num_minibatches = B_train;
    while (B_train % cfg.num_minibatches != 0 && cfg.num_minibatches > 1) cfg.num_minibatches--;

    const uint32_t   T            = cfg.bptt_horizon;
    const uint32_t   H            = (cfg.hidden_size + 3u) & ~3u;
    const uint32_t   L            = std::min(cfg.num_layers, MAX_LAYERS);
    const uint32_t   O            = act_spec.actor_out_dim;
    const uint32_t   O_pad        = (O + 3u) & ~3u;
    const uint32_t   act_stride   = act_spec.action_stride();
    const uint32_t   obs_dim      = espec.obs_dim;
    const uint32_t   obs_dim_pad  = (obs_dim + 3u) & ~3u;
    const uint32_t   MB           = B_train / cfg.num_minibatches;
    const uint32_t   N_mb         = T * MB;
    const uint32_t   steps_per_iter = B * T;
    const uint32_t   total_iters  = static_cast<uint32_t>((cfg.total_steps + steps_per_iter - 1ULL) / steps_per_iter);
    const uint32_t   total_updates_per_iter = cfg.update_epochs * cfg.num_minibatches;
    const uint32_t   num_slots    = cfg.async_mode ? 2u : 1u;
    const size_t     h_elem_bytes = use_fp16 ? sizeof(uint16_t) : sizeof(float);

    const uint32_t   conv_c       = (cfg.obs_c > 0u) ? cfg.obs_c : espec.obs_c;
    const uint32_t   conv_h       = (cfg.obs_c > 0u) ? cfg.obs_h : espec.obs_h;
    const uint32_t   conv_w       = (cfg.obs_c > 0u) ? cfg.obs_w : espec.obs_w;
    const ConvSpec   conv_spec    = ConvSpec::make(obs_dim, conv_c, conv_h, conv_w);

    if (!cfg.quiet && (espec.type == EnvType::PluginCpu || espec.type == EnvType::PluginGpu ||
                       conv_spec.enabled() || has_mask || cfg.use_symlog || self_play)) {
        std::printf("[metalpuffer] Env '%s': obs=%u (%s) | action=%s%s | agents/env=%u | obs_rms=%s | symlog=%s%s\n",
                    espec.name.c_str(), obs_dim, conv_spec.describe().c_str(),
                    act_spec.describe().c_str(), has_mask ? "+mask" : "",
                    K_agents, cfg.use_obs_rms ? "on" : "off",
                    cfg.use_symlog ? "on" : "off",
                    self_play ? " | SELF-PLAY LEAGUE" : "");
    }

    // 1. Initialize Learner PufferNet (+ optional frozen Opponent PufferNet for --self-play)
    const uint32_t rollout_batch = (cfg.backend == BackendType::CPU || self_play) ? B_half : B;
    PufferNet net;
    net.init(ctx, obs_dim, H, L, act_spec, rollout_batch, T, MB, cfg.seed, use_fp16, false, conv_spec, cfg.use_symlog);

    if (!cfg.load_path.empty()) {
        if (!net.load_checkpoint(cfg.load_path)) return result;
        if (use_fp16) net.sync_weights_to_fp16(ctx);
    }
    const bool use_rms = cfg.use_obs_rms || net.has_obs_rms;
    net.has_obs_rms = use_rms;

    PufferNet opp_net;
    SelfPlayPool sp_pool;
    if (self_play) {
        opp_net.init(ctx, obs_dim, H, L, act_spec, B_half, 0u, 0u, cfg.seed + 999ULL, use_fp16, false, conv_spec, net.use_symlog);
        sp_pool.init(cfg.sp_pool_size, net.weights_arena.total_bytes, obs_dim);
    }

    // 2. Register and finalize single static contiguous Rollout Arena
    Arena rollout_arena;
    RolloutSlot slots[2];
    const uint32_t slot_obs_cols = gpu_obs_f16 ? obs_dim_pad : obs_dim;
    const size_t   slot_obs_elem = gpu_obs_f16 ? sizeof(uint16_t) : sizeof(float);
    const uint32_t mask_cols     = has_mask ? O : 1u;

    for (uint32_t s = 0; s < num_slots; ++s) {
        rollout_arena.reg(slots[s].obs,        {T + 1u, B, slot_obs_cols}, slot_obs_elem);
        rollout_arena.reg(slots[s].masks,      {T + 1u, B, mask_cols},     sizeof(uint8_t));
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
    Tensor mb_actions, mb_logprobs, mb_values, mb_dones, mb_adv, mb_ret, mb_masks;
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
        rollout_arena.reg(perm_tensor[k], {cfg.update_epochs, B_train}, sizeof(uint32_t));
        rollout_arena.reg_bytes(metrics_array[k], static_cast<size_t>(total_updates_per_iter) * sizeof(PpoMetricsBuf));
    }
    rollout_arena.reg(mb_actions,  {N_mb, act_stride}, sizeof(uint32_t));
    rollout_arena.reg(mb_logprobs, {N_mb});
    rollout_arena.reg(mb_values,   {N_mb});
    rollout_arena.reg(mb_dones,    {N_mb});
    rollout_arena.reg(mb_adv,      {N_mb});
    rollout_arena.reg(mb_ret,      {N_mb});
    rollout_arena.reg(mb_masks,    {has_mask ? N_mb : 1u, mask_cols}, sizeof(uint8_t));
    rollout_arena.reg(adv_partials,  {64u * 3u});
    rollout_arena.reg(ppo_partials,  {128u * 21u});
    rollout_arena.reg(norm_partials, {128u});

    rollout_arena.finalize(ctx.device, "rollout");
    stats_tensor.ptr<EpisodeStatsBuf>()->num_metrics = espec.num_custom_metrics;

    // Pre-allocate MPSMatrix views for zero-copy obs[0..T] when direct GEMM input is valid
    const size_t step_obs_bytes  = static_cast<size_t>(B) * slot_obs_cols * slot_obs_elem;
    const size_t half_obs_bytes  = static_cast<size_t>(B_half) * slot_obs_cols * slot_obs_elem;
    const size_t step_mask_bytes = static_cast<size_t>(B) * mask_cols;
    const bool gpu_direct_obs    = !use_rms && (gpu_obs_f16 || obs_dim == obs_dim_pad);
    const bool cpu_direct_obs    = !use_fp16 && !use_rms && (obs_dim == obs_dim_pad);

    for (uint32_t s = 0; s < num_slots; ++s) {
        if (cfg.backend == BackendType::GPU && gpu_direct_obs && !conv_spec.enabled()) {
            MPSDataType odt = gpu_obs_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
            if (self_play) {
                slots[s].obs_mats_half[0].resize(T + 1u);
                slots[s].obs_mats_half[1].resize(T + 1u);
                for (uint32_t t = 0; t <= T; ++t) {
                    slots[s].obs_mats_half[0][t] = make_mps_matrix(slots[s].obs, B_half, slot_obs_cols, t * step_obs_bytes, odt);
                    slots[s].obs_mats_half[1][t] = make_mps_matrix(slots[s].obs, B_half, slot_obs_cols, t * step_obs_bytes + half_obs_bytes, odt);
                }
            } else {
                slots[s].obs_mats_full.resize(T + 1u);
                for (uint32_t t = 0; t <= T; ++t) {
                    slots[s].obs_mats_full[t] = make_mps_matrix(slots[s].obs, B, slot_obs_cols, t * step_obs_bytes, odt);
                }
            }
        } else if (cfg.backend == BackendType::CPU && cpu_direct_obs && !conv_spec.enabled()) {
            slots[s].obs_mats_half[0].resize(T + 1u);
            slots[s].obs_mats_half[1].resize(T + 1u);
            for (uint32_t t = 0; t <= T; ++t) {
                slots[s].obs_mats_half[0][t] = make_mps_matrix(slots[s].obs, B_half, obs_dim, t * step_obs_bytes, MPSDataTypeFloat32);
                slots[s].obs_mats_half[1][t] = make_mps_matrix(slots[s].obs, B_half, obs_dim, t * step_obs_bytes + half_obs_bytes, MPSDataTypeFloat32);
            }
        }
    }

    // Cache PSOs
    id<MTLComputePipelineState> pso_copy_f32    = ctx.pso("copy_f32");
    id<MTLComputePipelineState> pso_copy_f16    = ctx.pso("copy_f16");
    id<MTLComputePipelineState> pso_copy_u8     = ctx.pso("copy_u8");
    id<MTLComputePipelineState> pso_rng_init    = ctx.pso("policy_rng_init");
    id<MTLComputePipelineState> pso_gae         = ctx.pso("gae_compute");
    id<MTLComputePipelineState> pso_g_obs       = ctx.pso(gpu_obs_f16 ? "gather_minibatch_obs_f16"
                                                                      : (use_fp16 ? "gather_minibatch_obs_f32_to_f16"
                                                                                  : "gather_minibatch_obs"));
    id<MTLComputePipelineState> pso_g_scal      = ctx.pso("gather_minibatch_scalars");
    id<MTLComputePipelineState> pso_g_h0        = ctx.pso(use_fp16 ? "gather_minibatch_h0_f16" : "gather_minibatch_h0");
    id<MTLComputePipelineState> pso_g_masks     = ctx.pso("gather_minibatch_masks");
    id<MTLComputePipelineState> pso_adv_p1      = ctx.pso("adv_stats_p1");
    id<MTLComputePipelineState> pso_adv_p2      = ctx.pso("adv_stats_p2");
    id<MTLComputePipelineState> pso_ppo_p1      = ctx.pso(use_fp16 ? "ppo_loss_grad_p1_f16" : "ppo_loss_grad_p1");
    id<MTLComputePipelineState> pso_ppo_fin     = ctx.pso("ppo_loss_metrics_finalize");
    id<MTLComputePipelineState> pso_norm_p1     = ctx.pso("grad_norm_sq_p1");
    id<MTLComputePipelineState> pso_adamw       = ctx.pso(use_fp16 ? "adamw_fused_clip_step_f16" : "adamw_fused_clip_step");

    // 3. Startup initialization (policy RNGs + initial env reset + initial obs_rms + Self-Play anchor #0)
    {
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            SampleParams sp{};
            sp.B = B; sp.H = H; sp.actor_out_dim = O;
            sp.step_seed_lo = static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFu);
            sp.step_seed_hi = static_cast<uint32_t>(cfg.seed >> 32);
            [enc setBuffer:policy_rngs.buf offset:policy_rngs.offset_bytes atIndex:0];
            [enc setBytes:&sp length:sizeof(sp) atIndex:1];
            dispatch_1d(enc, pso_rng_init, B);

            if (cfg.backend == BackendType::GPU) {
                EnvKernelParams ep{B, obs_dim, obs_dim_pad,
                                   static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFu),
                                   static_cast<uint32_t>(cfg.seed >> 32), act_stride, O, 0u};
                [enc setBuffer:env_states.buf     offset:env_states.offset_bytes     atIndex:0];
                [enc setBuffer:slots[0].obs.buf   offset:slots[0].obs.offset_bytes   atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                [enc setBuffer:slots[0].masks.buf offset:slots[0].masks.offset_bytes atIndex:3];
                uint32_t init_threads = (espec.type == EnvType::PluginGpu && K_agents > 1u) ? (B / K_agents) : B;
                dispatch_1d(enc, lenv.pso_env_init, init_threads);

                if (use_rms && net.rms_count.host_ptr[0] < 1.0f) {
                    net.encode_obs_rms_update(enc, slots[0].obs.buf, slots[0].obs.offset_bytes, B, gpu_obs_f16);
                }
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        if (cfg.backend == BackendType::CPU) {
            init_cpu_envs(lenv, env_states.raw_ptr, slots[0].obs.host_ptr,
                          has_mask ? slots[0].masks.u8_ptr() : nullptr, B, cfg.seed);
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
        for (uint32_t b = 0; b < B; ++b) slots[0].dones.host_ptr[b] = 1.0f;
        if (self_play) {
            sp_pool.snapshot(net, 0u); // Snapshot #0: Elo 1000 anchor
        }
    }

    Pcg32 host_rng;
    pcg32_seed(&host_rng, cfg.seed ^ 0x9E3779B97F4A7C15ULL, 777ULL);

    auto fill_permutations = [&](uint32_t buf_idx) {
        uint32_t* perm_ptr = perm_tensor[buf_idx].u32_ptr();
        for (uint32_t e = 0; e < cfg.update_epochs; ++e) {
            uint32_t* p = perm_ptr + static_cast<size_t>(e) * B_train;
            for (uint32_t i = 0; i < B_train; ++i) p[i] = i;
            for (uint32_t i = B_train - 1u; i > 0u; --i) {
                uint32_t j = pcg32_bounded(&host_rng, i + 1u);
                std::swap(p[i], p[j]);
            }
        }
    };

    // Helper: prepare GPU rollout obs buffer+matrix for a given net (full B or half M)
    struct ObsView {
        id<MTLBuffer> buf;
        size_t        off;
        uint32_t      row_stride;
        MPSMatrix*    mat;
    };
    auto prep_gpu_obs = [&](id<MTLCommandBuffer> cmd, const PufferNet& pnet, RolloutSlot& sl, uint32_t t, int half_idx) -> ObsView {
        const uint32_t rows = (half_idx >= 0) ? B_half : B;
        const size_t src_off = sl.obs.offset_bytes + t * step_obs_bytes + ((half_idx == 1) ? half_obs_bytes : 0u);
        const bool direct = !pnet.has_obs_rms && (gpu_obs_f16 || obs_dim == obs_dim_pad);
        if (direct) {
            MPSMatrix* m = (!conv_spec.enabled())
                ? ((half_idx >= 0) ? sl.obs_mats_half[half_idx][t] : sl.obs_mats_full[t])
                : nil;
            return {sl.obs.buf, src_off, slot_obs_cols, m};
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bp{rows, obs_dim, obs_dim_pad, pnet.has_obs_rms ? 1.0f : 0.0f};
        [enc setBuffer:sl.obs.buf          offset:src_off                      atIndex:0];
        [enc setBuffer:pnet.r_obs_work.buf offset:pnet.r_obs_work.offset_bytes atIndex:1];
        [enc setBuffer:pnet.rms_mean.buf   offset:pnet.rms_mean.offset_bytes   atIndex:2];
        [enc setBuffer:pnet.rms_inv_std.buf offset:pnet.rms_inv_std.offset_bytes atIndex:3];
        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
        dispatch_2d(enc, gpu_obs_f16 ? pnet.pso_norm_obs_f16 : pnet.pso_norm_obs_f32, obs_dim_pad, rows, 32u, 8u);
        [enc endEncoding];
        return {pnet.r_obs_work.buf, pnet.r_obs_work.offset_bytes, obs_dim_pad, pnet.m_r_obs_work};
    };

    auto prep_cpu_obs = [&](id<MTLCommandBuffer> cmd, const PufferNet& pnet, RolloutSlot& sl, uint32_t t, uint32_t half) -> ObsView {
        const size_t src_off = sl.obs.offset_bytes + t * step_obs_bytes + half * half_obs_bytes;
        const bool direct = !use_fp16 && !pnet.has_obs_rms && (obs_dim == obs_dim_pad);
        if (direct) {
            return {sl.obs.buf, src_off, obs_dim, conv_spec.enabled() ? nil : sl.obs_mats_half[half][t]};
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bp{B_half, obs_dim, obs_dim_pad, pnet.has_obs_rms ? 1.0f : 0.0f};
        [enc setBuffer:sl.obs.buf          offset:src_off                      atIndex:0];
        [enc setBuffer:pnet.r_obs_work.buf offset:pnet.r_obs_work.offset_bytes atIndex:1];
        [enc setBuffer:pnet.rms_mean.buf   offset:pnet.rms_mean.offset_bytes   atIndex:2];
        [enc setBuffer:pnet.rms_inv_std.buf offset:pnet.rms_inv_std.offset_bytes atIndex:3];
        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
        dispatch_2d(enc, use_fp16 ? pnet.pso_cast_obs : pnet.pso_norm_obs_f32, obs_dim_pad, B_half, 32u, 8u);
        [enc endEncoding];
        return {pnet.r_obs_work.buf, pnet.r_obs_work.offset_bytes, obs_dim_pad, pnet.m_r_obs_work};
    };

    // Helper: encode entire T-step GPU rollout (+ bootstrap) into ONE MTLCommandBuffer
    const size_t h_layer_stride = static_cast<size_t>(B) * H * h_elem_bytes;
    const size_t half_h_bytes   = static_cast<size_t>(B_half) * H * h_elem_bytes;
    const uint32_t gpu_step_threads = (espec.type == EnvType::PluginGpu && K_agents > 1u) ? (B / K_agents) : B;

    auto encode_gpu_rollout = [&](id<MTLCommandBuffer> cmd, uint32_t slot_idx, uint32_t prev_slot_idx, bool copy_from_prev) {
        RolloutSlot& sl = slots[slot_idx];
        RolloutSlot& prev_sl = slots[prev_slot_idx];
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (self_play && use_fp16) {
                opp_net.encode_sync_weights_to_fp16(enc);
            }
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

                if (has_mask) {
                    uint32_t m_cnt = B * O;
                    [enc setBuffer:prev_sl.masks.buf offset:prev_sl.masks.offset_bytes + T * step_mask_bytes atIndex:0];
                    [enc setBuffer:sl.masks.buf      offset:sl.masks.offset_bytes                            atIndex:1];
                    [enc setBytes:&m_cnt length:sizeof(m_cnt) atIndex:2];
                    dispatch_1d(enc, pso_copy_u8, m_cnt);
                }
            }
            uint32_t h_cnt = L * B * H;
            [enc setBuffer:h_state.buf     offset:h_state.offset_bytes     atIndex:0];
            [enc setBuffer:sl.h0_saved.buf offset:sl.h0_saved.offset_bytes atIndex:1];
            [enc setBytes:&h_cnt length:sizeof(h_cnt) atIndex:2];
            dispatch_1d(enc, use_fp16 ? pso_copy_f16 : pso_copy_f32, h_cnt);
            [enc endEncoding];
        }

        const EnvKernelParams ep{B, obs_dim, obs_dim_pad, 0u, 0u, act_stride, O, 0u};

        for (uint32_t t = 0; t < T; ++t) {
            const size_t tb_f32_off      = static_cast<size_t>(t) * B * sizeof(float);
            const size_t tb_act_off      = static_cast<size_t>(t) * B * act_stride * sizeof(uint32_t);
            const size_t tb_mask_off     = static_cast<size_t>(t) * step_mask_bytes;
            const size_t next_tb_f32_off = static_cast<size_t>(t + 1u) * B * sizeof(float);

            if (!self_play) {
                ObsView ov = prep_gpu_obs(cmd, net, sl, t, -1);
                const Tensor* x_final = net.encode_rollout_body(
                    cmd, ov.buf, ov.off, ov.row_stride, ov.mat,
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
                    sl.masks.buf,    sl.masks.offset_bytes    + tb_mask_off,
                    has_mask, false
                );
                [enc setBuffer:env_states.buf   offset:env_states.offset_bytes                          atIndex:0];
                [enc setBuffer:sl.actions.buf   offset:sl.actions.offset_bytes + tb_act_off             atIndex:1];
                [enc setBuffer:sl.obs.buf       offset:sl.obs.offset_bytes + (t + 1u) * step_obs_bytes  atIndex:2];
                [enc setBuffer:sl.rewards.buf   offset:sl.rewards.offset_bytes + tb_f32_off             atIndex:3];
                [enc setBuffer:sl.dones.buf     offset:sl.dones.offset_bytes + next_tb_f32_off          atIndex:4];
                [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes                        atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc setBuffer:sl.masks.buf     offset:sl.masks.offset_bytes + (t + 1u) * step_mask_bytes atIndex:7];
                dispatch_1d(enc, lenv.pso_env_step, gpu_step_threads);
                [enc endEncoding];
            } else {
                // Self-Play: Seat 0 [0..M-1] uses live `net`, Seat 1 [M..2M-1] uses frozen `opp_net`
                ObsView ov0 = prep_gpu_obs(cmd, net, sl, t, 0);
                const Tensor* xf0 = net.encode_rollout_body(
                    cmd, ov0.buf, ov0.off, ov0.row_stride, ov0.mat,
                    sl.dones.buf, sl.dones.offset_bytes + tb_f32_off,
                    h_state.buf, h_state.offset_bytes, h_layer_stride,
                    h_state.buf, h_state.offset_bytes
                );
                ObsView ov1 = prep_gpu_obs(cmd, opp_net, sl, t, 1);
                const Tensor* xf1 = opp_net.encode_rollout_body(
                    cmd, ov1.buf, ov1.off, ov1.row_stride, ov1.mat,
                    sl.dones.buf, sl.dones.offset_bytes + tb_f32_off + B_half * sizeof(float),
                    h_state.buf, h_state.offset_bytes + half_h_bytes, h_layer_stride,
                    h_state.buf, h_state.offset_bytes + half_h_bytes
                );

                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                net.encode_rollout_heads_sample(
                    enc, xf0,
                    policy_rngs.buf, policy_rngs.offset_bytes,
                    sl.actions.buf,  sl.actions.offset_bytes  + tb_act_off,
                    sl.logprobs.buf, sl.logprobs.offset_bytes + tb_f32_off,
                    sl.values.buf,   sl.values.offset_bytes   + tb_f32_off,
                    sl.masks.buf,    sl.masks.offset_bytes    + tb_mask_off,
                    has_mask, false
                );
                opp_net.encode_rollout_heads_sample(
                    enc, xf1,
                    policy_rngs.buf, policy_rngs.offset_bytes + static_cast<size_t>(B_half) * sizeof(Pcg32),
                    sl.actions.buf,  sl.actions.offset_bytes  + tb_act_off + static_cast<size_t>(B_half) * act_stride * sizeof(uint32_t),
                    sl.logprobs.buf, sl.logprobs.offset_bytes + tb_f32_off + static_cast<size_t>(B_half) * sizeof(float),
                    sl.values.buf,   sl.values.offset_bytes   + tb_f32_off + static_cast<size_t>(B_half) * sizeof(float),
                    sl.masks.buf,    sl.masks.offset_bytes    + tb_mask_off + static_cast<size_t>(B_half) * mask_cols,
                    has_mask, false
                );

                [enc setBuffer:env_states.buf   offset:env_states.offset_bytes                            atIndex:0];
                [enc setBuffer:sl.actions.buf   offset:sl.actions.offset_bytes + tb_act_off               atIndex:1];
                [enc setBuffer:sl.obs.buf       offset:sl.obs.offset_bytes + (t + 1u) * step_obs_bytes    atIndex:2];
                [enc setBuffer:sl.rewards.buf   offset:sl.rewards.offset_bytes + tb_f32_off               atIndex:3];
                [enc setBuffer:sl.dones.buf     offset:sl.dones.offset_bytes + next_tb_f32_off            atIndex:4];
                [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes                          atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc setBuffer:sl.masks.buf     offset:sl.masks.offset_bytes + (t + 1u) * step_mask_bytes atIndex:7];
                dispatch_1d(enc, lenv.pso_env_step, gpu_step_threads);
                [enc endEncoding];
            }
        }

        // Bootstrap value on (obs[T], dones[T]) for learner trajectories
        ObsView bov = prep_gpu_obs(cmd, net, sl, T, self_play ? 0 : -1);
        const Tensor* x_boot = net.encode_rollout_body(
            cmd, bov.buf, bov.off, bov.row_stride, bov.mat,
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

    // Helper: CPU Zero-Copy UMA Ping-Pong Rollout (or CPU Self-Play)
    auto run_cpu_rollout = [&](uint32_t slot_idx, uint32_t prev_slot_idx, bool copy_from_prev, double& sync_accum_ms) {
        RolloutSlot& sl = slots[slot_idx];
        RolloutSlot& prev_sl = slots[prev_slot_idx];
        if (copy_from_prev) {
            std::memcpy(sl.obs.raw_ptr, reinterpret_cast<uint8_t*>(prev_sl.obs.raw_ptr) + T * step_obs_bytes, step_obs_bytes);
            std::memcpy(sl.dones.host_ptr, prev_sl.dones.host_ptr + static_cast<size_t>(T) * B, static_cast<size_t>(B) * sizeof(float));
            if (has_mask) {
                std::memcpy(sl.masks.raw_ptr, reinterpret_cast<uint8_t*>(prev_sl.masks.raw_ptr) + T * step_mask_bytes, step_mask_bytes);
            }
        }
        std::memcpy(sl.h0_saved.raw_ptr, h_state.raw_ptr, h_state.byte_size());

        auto launch_gpu_half = [&](uint32_t t, uint32_t half, const PufferNet& pnet, bool sync_opp) -> id<MTLCommandBuffer> {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
            if (sync_opp && use_fp16) {
                id<MTLComputeCommandEncoder> senc = [cmd computeCommandEncoder];
                pnet.encode_sync_weights_to_fp16(senc);
                [senc endEncoding];
            }
            const size_t base_elem = static_cast<size_t>(t) * B + static_cast<size_t>(half) * B_half;
            ObsView ov = prep_cpu_obs(cmd, pnet, sl, t, half);
            const Tensor* x_final = pnet.encode_rollout_body(
                cmd, ov.buf, ov.off, ov.row_stride, ov.mat,
                sl.dones.buf, sl.dones.offset_bytes + base_elem * sizeof(float),
                h_state.buf, h_state.offset_bytes + half * half_h_bytes, h_layer_stride,
                h_state.buf, h_state.offset_bytes + half * half_h_bytes
            );
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            pnet.encode_rollout_heads_sample(
                enc, x_final,
                policy_rngs.buf, policy_rngs.offset_bytes + static_cast<size_t>(half) * B_half * sizeof(Pcg32),
                sl.actions.buf,  sl.actions.offset_bytes  + base_elem * act_stride * sizeof(uint32_t),
                sl.logprobs.buf, sl.logprobs.offset_bytes + base_elem * sizeof(float),
                sl.values.buf,   sl.values.offset_bytes   + base_elem * sizeof(float),
                sl.masks.buf,    sl.masks.offset_bytes    + base_elem * mask_cols,
                has_mask, false
            );
            [enc endEncoding];
            [cmd commit];
            return cmd;
        };

        auto make_penv = [&](uint32_t t) -> PufferEnv {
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
            penv.action_masks   = has_mask ? (sl.masks.u8_ptr() + static_cast<size_t>(t + 1u) * B * O) : nullptr;
            penv.actor_out_dim  = O;
            return penv;
        };

        if (!self_play) {
            id<MTLCommandBuffer> cmdA = launch_gpu_half(0, 0, net, false);
            double sw0 = now_sec();
            [cmdA waitUntilCompleted];
            sync_accum_ms += (now_sec() - sw0) * 1000.0;

            for (uint32_t t = 0; t < T; ++t) {
                PufferEnv penv = make_penv(t);
                id<MTLCommandBuffer> cmdB = launch_gpu_half(t, 1, net, false);
                step_cpu_slice(lenv, penv, 0u, B_half);
                double sw1 = now_sec();
                [cmdB waitUntilCompleted];
                sync_accum_ms += (now_sec() - sw1) * 1000.0;

                id<MTLCommandBuffer> nextA = nil;
                if (t + 1u < T) nextA = launch_gpu_half(t + 1u, 0, net, false);
                step_cpu_slice(lenv, penv, B_half, B_half);
                if (nextA) {
                    double sw2 = now_sec();
                    [nextA waitUntilCompleted];
                    sync_accum_ms += (now_sec() - sw2) * 1000.0;
                }
            }
        } else {
            for (uint32_t t = 0; t < T; ++t) {
                id<MTLCommandBuffer> cmd0 = launch_gpu_half(t, 0, net, false);
                id<MTLCommandBuffer> cmd1 = launch_gpu_half(t, 1, opp_net, t == 0u);
                double sw = now_sec();
                [cmd1 waitUntilCompleted];
                (void)cmd0;
                sync_accum_ms += (now_sec() - sw) * 1000.0;
                PufferEnv penv = make_penv(t);
                step_cpu_slice(lenv, penv, 0u, B);
            }
        }

        id<MTLCommandBuffer> cmdBoot = [ctx.queue commandBufferWithUnretainedReferences];
        uint32_t boot_halves = self_play ? 1u : 2u;
        for (uint32_t half = 0; half < boot_halves; ++half) {
            const size_t base_elem = static_cast<size_t>(T) * B + static_cast<size_t>(half) * B_half;
            ObsView ov = prep_cpu_obs(cmdBoot, net, sl, T, half);
            const Tensor* x_boot = net.encode_rollout_body(
                cmdBoot, ov.buf, ov.off, ov.row_stride, ov.mat,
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
        pp.use_action_mask = has_mask ? 1u : 0u;
        pp.use_symlog      = net.use_symlog ? 1u : 0u;
        pp.clip_coef       = cfg.clip_coef;
        pp.vf_coef         = cfg.vf_coef;
        pp.ent_coef        = cfg.ent_coef;
        pp.grad_scale      = ppo_grad_scale;
        for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) pp.branch_sizes[i] = act_spec.branch_sizes[i];

        const Tensor& perm_t = perm_tensor[buf_idx];
        const Tensor& met_t  = metrics_array[buf_idx];

        for (uint32_t e = 0; e < cfg.update_epochs; ++e) {
            const size_t perm_off = perm_t.offset_bytes + static_cast<size_t>(e) * B_train * sizeof(uint32_t);
            for (uint32_t mbi = 0; mbi < cfg.num_minibatches; ++mbi) {
                adam_step += 1ULL;
                const uint32_t m_idx = e * cfg.num_minibatches + mbi;
                const size_t metrics_off = met_t.offset_bytes + static_cast<size_t>(m_idx) * sizeof(PpoMetricsBuf);
                const GatherParams gp{T, B, MB, obs_dim, obs_dim_pad, H, L, mbi * MB, act_stride, use_rms ? 1u : 0u, O, 0u};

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

                    if (has_mask) {
                        [enc setBuffer:sl.masks.buf offset:sl.masks.offset_bytes atIndex:0];
                        [enc setBuffer:perm_t.buf   offset:perm_off              atIndex:1];
                        [enc setBuffer:mb_masks.buf offset:mb_masks.offset_bytes atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        dispatch_1d(enc, pso_g_masks, N_mb * O);
                    }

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

                net.encode_train_forward(cmd, mb_dones);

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
                    [enc setBuffer:mb_masks.buf       offset:mb_masks.offset_bytes       atIndex:13];
                    dispatch_groups(enc, pso_ppo_p1, 128u, 256u);

                    [enc setBuffer:ppo_partials.buf  offset:ppo_partials.offset_bytes  atIndex:0];
                    [enc setBuffer:met_t.buf         offset:metrics_off                atIndex:1];
                    [enc setBuffer:net.d_log_std.buf offset:net.d_log_std.offset_bytes atIndex:2];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                    dispatch_groups(enc, pso_ppo_fin, 1u, 128u);
                    [enc endEncoding];
                }

                net.encode_train_backward(cmd, mb_dones);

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

        if (use_rms) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            net.encode_obs_rms_update(enc, sl.obs.buf, sl.obs.offset_bytes, T * B, gpu_obs_f16);
            [enc endEncoding];
        }
    };

    // 4. Episode & Custom Telemetry Rolling Window (zero hot-loop allocs)
    static constexpr size_t EP_WINDOW = 512;
    const uint32_t num_cm = espec.num_custom_metrics;
    float ep_ret_ring[EP_WINDOW];
    float ep_len_ring[EP_WINDOW];
    float cm_ring[MAX_CUSTOM_METRICS][EP_WINDOW];
    size_t ep_ring_count = 0, ep_ring_head = 0;
    double ep_ret_sum = 0.0, ep_len_sum = 0.0;
    double cm_sum[MAX_CUSTOM_METRICS] = {};
    uint32_t last_stats_idx = 0;
    uint64_t total_episodes = 0;

    struct IterBatchStats {
        uint32_t eps = 0;
        double   win_sum = 0.0;
    };
    auto drain_episode_stats = [&]() -> IterBatchStats {
        IterBatchStats bs{};
        EpisodeStatsBuf* sb = stats_tensor.ptr<EpisodeStatsBuf>();
        uint32_t cur = __atomic_load_n(&sb->write_idx, __ATOMIC_RELAXED);
        uint32_t delta = cur - last_stats_idx;
        if (delta == 0u) return bs;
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
            // Self-play win outcome: custom metric 0 (win_rate in [0,1]) if provided, else sign(return)
            double w = (num_cm > 0u) ? static_cast<double>(sb->metrics[0][slot])
                                     : ((r > 0.0f) ? 1.0 : ((r < 0.0f) ? 0.0 : 0.5));
            bs.win_sum += w;
            bs.eps++;
            ep_ring_head = (ep_ring_head + 1u) % EP_WINDOW;
        }
        last_stats_idx = cur;
        return bs;
    };

    // 5. Launch Dashboard
    Dashboard dash;
    dash.start(cfg);

    RuntimeMetrics m{};
    m.device_name        = ctx.device_name;
    m.env_name           = espec.name;
    m.backend_name       = std::string((cfg.backend == BackendType::GPU) ? "gpu" : "cpu")
                         + (self_play ? "-sp" : (cfg.async_mode ? "-async" : ""))
                         + (use_fp16 ? "-fp16" : "-fp32");
    m.num_envs           = B;
    m.hidden_size        = H;
    m.total_params       = net.logical_param_count();
    m.uma_mb             = net.total_arena_mb() + (self_play ? opp_net.total_arena_mb() : 0.0) + rollout_arena.mb();
    m.target_steps       = cfg.total_steps;
    m.total_iterations   = total_iters;
    m.num_custom_metrics = num_cm;
    for (uint32_t c = 0; c < num_cm; ++c) m.custom_metric_names[c] = espec.custom_metric_names[c];
    m.self_play_active   = self_play;
    m.elo                = 1000.0f;
    m.sp_pool_count      = self_play ? sp_pool.count : 0u;

    Env0Snapshot env0{};
    const double t_global_start = now_sec();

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
                run_cpu_rollout(0u, 0u, false, dummy_sync);
                id<MTLCommandBuffer> cmdG = [ctx.queue commandBufferWithUnretainedReferences];
                encode_gae(cmdG, 0u);
                [cmdG commit];
                [cmdG waitUntilCompleted];
            }
        }
    }

    // 6. Main Training Hot Loop
    double ema_rollout_ms = 0.0, ema_gae_ms = 0.0, ema_train_ms = 0.0, ema_sync_ms = 0.0;
    bool ema_init = false;

    auto finish_iter_metrics = [&](uint32_t finished_it, uint32_t buf_idx, float lr_used, int32_t opp_id_used,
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
        IterBatchStats bs = drain_episode_stats();

        if (self_play && opp_id_used >= 0) {
            if (bs.eps > 0u) {
                sp_pool.record_batch_result(static_cast<uint32_t>(opp_id_used), bs.win_sum / static_cast<double>(bs.eps), bs.eps);
            }
            if (((finished_it + 1u) % std::max(1u, cfg.sp_snapshot_every)) == 0u) {
                sp_pool.snapshot(net, finished_it + 1u);
            }
            m.elo           = sp_pool.learner_elo;
            m.sp_pool_count = sp_pool.count;
            m.sp_opp_id     = opp_id_used;
        }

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
        for (uint32_t c = 0; c < num_cm; ++c) {
            m.custom_metric_vals[c] = (ep_ring_count > 0) ? static_cast<float>(cm_sum[c] / static_cast<double>(ep_ring_count)) : 0.0f;
        }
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

    if (cfg.backend == BackendType::GPU && !cfg.async_mode && !self_play) {
        // 1-Deep Pipelined Synchronous GPU Execution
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
                    finish_iter_metrics(prev_it, prev_buf, prev_lr, -1, r_ms, g_ms, t_ms, s_ms, false);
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
            finish_iter_metrics(prev_it, prev_buf, prev_lr, -1, r_ms, g_ms, t_ms, s_ms, true);
        }
    } else {
        // Synchronous Self-Play, CPU Ping-Pong, or Async Double-Buffered path
        for (uint32_t it = 0; it < total_iters; ++it) {
            @autoreleasepool {
                const uint32_t buf_idx = it & 1u;
                const float frac = 1.0f - static_cast<float>(it) / static_cast<float>(std::max(1u, total_iters));
                const float cur_lr = cfg.anneal_lr ? std::max(cfg.lr * frac, cfg.lr * 0.02f) : cfg.lr;
                double iter_rollout_ms = 0.0, iter_gae_ms = 0.0, iter_train_ms = 0.0, iter_sync_ms = 0.0;
                const double t_iter_start = now_sec();

                int32_t opp_id = -1;
                if (self_play) {
                    opp_id = static_cast<int32_t>(sp_pool.sample_opponent(&host_rng));
                    sp_pool.load_into(static_cast<uint32_t>(opp_id), opp_net);
                }

                fill_permutations(buf_idx);

                if (self_play && cfg.backend == BackendType::GPU) {
                    id<MTLCommandBuffer> cmdRoll = [ctx.queue commandBufferWithUnretainedReferences];
                    encode_gpu_rollout(cmdRoll, 0u, 0u, it > 0u);
                    [cmdRoll commit];

                    id<MTLCommandBuffer> cmdGae = [ctx.queue commandBufferWithUnretainedReferences];
                    encode_gae(cmdGae, 0u);
                    [cmdGae commit];

                    id<MTLCommandBuffer> cmdTrain = [ctx.queue commandBufferWithUnretainedReferences];
                    encode_ppo_train(cmdTrain, 0u, buf_idx, cur_lr);
                    [cmdTrain commit];

                    [cmdTrain waitUntilCompleted];
                    double wall_ms = (now_sec() - t_iter_start) * 1000.0;
                    iter_rollout_ms = (cmdRoll.GPUEndTime  - cmdRoll.GPUStartTime)  * 1000.0;
                    iter_gae_ms     = (cmdGae.GPUEndTime   - cmdGae.GPUStartTime)   * 1000.0;
                    iter_train_ms   = (cmdTrain.GPUEndTime - cmdTrain.GPUStartTime) * 1000.0;
                    iter_sync_ms    = std::max(0.0, wall_ms - (iter_rollout_ms + iter_gae_ms + iter_train_ms));
                } else if (!cfg.async_mode) {
                    double r0 = now_sec();
                    run_cpu_rollout(0u, 0u, it > 0u, iter_sync_ms);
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
                        run_cpu_rollout(roll_slot, train_slot, true, iter_sync_ms);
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

                finish_iter_metrics(it, buf_idx, cur_lr, opp_id, iter_rollout_ms, iter_gae_ms, iter_train_ms, iter_sync_ms, (it + 1u == total_iters));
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
            std::printf("[metalpuffer] Saved checkpoint to %s (%.2f MB%s%s)\n",
                        cfg.save_path.c_str(), net.weights_arena.mb(),
                        net.has_obs_rms ? " + obs_rms" : "",
                        net.use_symlog ? " + symlog" : "");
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
// Sub-Second Policy Evaluator (Supports Conv2D, Masking, Symlog, Custom Metrics, Head-to-Head)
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
        std::fprintf(stderr, "[metalpuffer] ERROR: cannot read v5 checkpoint header from '%s'\n", cfg.load_path.c_str());
        return res;
    }

    const ConvSpec conv_spec = ConvSpec::make(hdr.obs_dim, hdr.conv_c_in, hdr.conv_h_in, hdr.conv_w_in,
                                              hdr.conv_c1 > 0u ? hdr.conv_c1 : 16u,
                                              hdr.conv_c2 > 0u ? hdr.conv_c2 : 32u);
    const bool h2h = (espec.agents_per_env == 2u) && (cfg.self_play || !cfg.eval_opp_path.empty());
    const bool has_mask = espec.has_action_mask;
    const uint32_t K_agents = std::max(1u, espec.agents_per_env);
    const uint32_t b_align  = (cfg.backend == BackendType::CPU || h2h) ? (2u * K_agents) : K_agents;
    const uint32_t B        = align_num_envs(std::min(cfg.num_envs, std::max(64u, cfg.eval_episodes * K_agents)), b_align);
    const uint32_t B_half   = B / 2u;
    const bool     use_fp16 = cfg.use_fp16;
    const bool     gpu_obs_f16 = (cfg.backend == BackendType::GPU) && use_fp16;
    const ActionSpec act_spec  = espec.act_spec;
    const uint32_t O           = act_spec.actor_out_dim;
    const uint32_t act_stride  = act_spec.action_stride();
    const uint32_t obs_dim     = espec.obs_dim;
    const uint32_t obs_dim_pad = (obs_dim + 3u) & ~3u;
    const uint32_t H           = hdr.hidden_size;
    const uint32_t L           = hdr.num_layers;
    const size_t   h_elem_bytes = use_fp16 ? sizeof(uint16_t) : sizeof(float);
    const uint32_t mask_cols   = has_mask ? O : 1u;

    const uint32_t rollout_batch = (cfg.backend == BackendType::CPU || h2h) ? B_half : B;
    PufferNet net;
    net.init(ctx, obs_dim, H, L, act_spec, rollout_batch, 0u, 0u, cfg.seed, use_fp16, false, conv_spec, hdr.use_symlog != 0u);
    if (!net.load_checkpoint(cfg.load_path)) return res;
    if (use_fp16) net.sync_weights_to_fp16(ctx);

    PufferNet opp_net;
    bool opp_deterministic = false;
    if (h2h) {
        ConvSpec opp_conv = conv_spec;
        uint32_t opp_H = H, opp_L = L;
        bool opp_symlog = net.use_symlog;
        if (!cfg.eval_opp_path.empty()) {
            CheckpointHeader ohdr{};
            if (!PufferNet::peek_checkpoint(cfg.eval_opp_path, ohdr)) {
                std::fprintf(stderr, "[metalpuffer] ERROR: cannot read opponent checkpoint '%s'\n", cfg.eval_opp_path.c_str());
                return res;
            }
            opp_H = ohdr.hidden_size;
            opp_L = ohdr.num_layers;
            opp_symlog = (ohdr.use_symlog != 0u);
            opp_conv = ConvSpec::make(ohdr.obs_dim, ohdr.conv_c_in, ohdr.conv_h_in, ohdr.conv_w_in,
                                      ohdr.conv_c1 > 0u ? ohdr.conv_c1 : 16u,
                                      ohdr.conv_c2 > 0u ? ohdr.conv_c2 : 32u);
        }
        opp_net.init(ctx, obs_dim, opp_H, opp_L, act_spec, B_half, 0u, 0u, cfg.seed + 7777ULL, use_fp16, false, opp_conv, opp_symlog);
        if (!cfg.eval_opp_path.empty()) {
            if (!opp_net.load_checkpoint(cfg.eval_opp_path)) return res;
            if (use_fp16) opp_net.sync_weights_to_fp16(ctx);
            opp_deterministic = cfg.eval_deterministic;
        } else {
            // Untrained baseline opponent plays stochastically (near-uniform legal moves)
            opp_deterministic = false;
        }
    }

    Arena eval_arena;
    const uint32_t obs_cols = gpu_obs_f16 ? obs_dim_pad : obs_dim;
    const size_t   obs_elem = gpu_obs_f16 ? sizeof(uint16_t) : sizeof(float);
    Tensor obs_buf, mask_buf, act_buf, lp_buf, val_buf, rew_buf, done_buf, h_state, h_state_opp, rng_buf, env_states, stats_tensor;
    Tensor cpu_term, cpu_trunc;

    eval_arena.reg(obs_buf,  {B, obs_cols},   obs_elem);
    eval_arena.reg(mask_buf, {B, mask_cols},  sizeof(uint8_t));
    eval_arena.reg(act_buf,  {B, act_stride}, sizeof(uint32_t));
    eval_arena.reg(lp_buf,   {B});
    eval_arena.reg(val_buf,  {B});
    eval_arena.reg(rew_buf,  {B});
    eval_arena.reg(done_buf, {B});
    eval_arena.reg(h_state,  {L, h2h ? B_half : B, H}, h_elem_bytes);
    if (h2h) eval_arena.reg(h_state_opp, {opp_net.num_layers, B_half, opp_net.hidden_size}, h_elem_bytes);
    eval_arena.reg_bytes(rng_buf,      static_cast<size_t>(B) * sizeof(Pcg32));
    eval_arena.reg_bytes(env_states,   static_cast<size_t>(B) * espec.state_bytes);
    eval_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf));
    if (cfg.backend == BackendType::CPU) {
        eval_arena.reg(cpu_term,  {B}, sizeof(uint8_t));
        eval_arena.reg(cpu_trunc, {B}, sizeof(uint8_t));
    }
    eval_arena.finalize(ctx.device, "eval");
    stats_tensor.ptr<EpisodeStatsBuf>()->num_metrics = espec.num_custom_metrics;

    const size_t half_obs_bytes = static_cast<size_t>(B_half) * obs_cols * obs_elem;
    const size_t h_layer_stride = static_cast<size_t>(h2h ? B_half : B) * H * h_elem_bytes;
    const size_t h_opp_stride   = h2h ? (static_cast<size_t>(B_half) * opp_net.hidden_size * h_elem_bytes) : 0u;
    const size_t half_h_bytes   = static_cast<size_t>(B_half) * H * h_elem_bytes;
    const uint32_t gpu_step_threads = (espec.type == EnvType::PluginGpu && K_agents > 1u) ? (B / K_agents) : B;

    MPSMatrix* m_gpu_obs = (!net.has_obs_rms && (gpu_obs_f16 || obs_dim == obs_dim_pad) && !conv_spec.enabled() && !h2h)
        ? make_mps_matrix(obs_buf, B, obs_cols, 0, gpu_obs_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32) : nil;
    MPSMatrix* m_half_obs[2] = {nil, nil};
    if ((cfg.backend == BackendType::GPU && h2h && (gpu_obs_f16 || obs_dim == obs_dim_pad)) ||
        (cfg.backend == BackendType::CPU && !use_fp16 && obs_dim == obs_dim_pad)) {
        MPSDataType odt = gpu_obs_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        if (!conv_spec.enabled()) m_half_obs[0] = make_mps_matrix(obs_buf, B_half, obs_cols, 0,              odt);
        if (!h2h ? !conv_spec.enabled() : !opp_net.conv.enabled())
            m_half_obs[1] = make_mps_matrix(obs_buf, B_half, obs_cols, half_obs_bytes, odt);
    }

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
                               static_cast<uint32_t>(cfg.seed >> 32), act_stride, O, 0u};
            [enc setBuffer:env_states.buf offset:env_states.offset_bytes atIndex:0];
            [enc setBuffer:obs_buf.buf    offset:obs_buf.offset_bytes    atIndex:1];
            [enc setBytes:&ep length:sizeof(ep) atIndex:2];
            [enc setBuffer:mask_buf.buf   offset:mask_buf.offset_bytes   atIndex:3];
            dispatch_1d(enc, lenv.pso_env_init, gpu_step_threads);
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
    if (cfg.backend == BackendType::CPU) {
        init_cpu_envs(lenv, env_states.raw_ptr, obs_buf.host_ptr,
                      has_mask ? mask_buf.u8_ptr() : nullptr, B, cfg.seed);
    }
    for (uint32_t b = 0; b < B; ++b) done_buf.host_ptr[b] = 1.0f;

    const uint32_t num_cm = espec.num_custom_metrics;
    std::vector<double> ep_rets, ep_lens;
    std::vector<double> cm_vals[MAX_CUSTOM_METRICS];
    ep_rets.reserve(cfg.eval_episodes + 256);
    ep_lens.reserve(cfg.eval_episodes + 256);
    for (uint32_t c = 0; c < num_cm; ++c) cm_vals[c].reserve(cfg.eval_episodes + 256);

    uint32_t last_idx = 0;
    const uint32_t chunk_steps = 32u;
    const uint64_t max_steps = std::max<uint64_t>(5000000ULL, static_cast<uint64_t>(cfg.eval_episodes) * 2048ULL);
    uint64_t total_steps = 0;

    const double t0 = now_sec();
    const EnvKernelParams ep{B, obs_dim, obs_dim_pad, 0u, 0u, act_stride, O, 0u};

    auto eval_gpu_half = [&](id<MTLCommandBuffer> cmd, const PufferNet& pnet, int half_idx, bool det) {
        const uint32_t rows = (half_idx >= 0) ? B_half : B;
        const size_t src_off = obs_buf.offset_bytes + ((half_idx == 1) ? half_obs_bytes : 0u);
        const bool direct = !pnet.has_obs_rms && (gpu_obs_f16 || obs_dim == obs_dim_pad);
        id<MTLBuffer> obuf = obs_buf.buf;
        size_t ooff = src_off;
        uint32_t ostride = obs_cols;
        MPSMatrix* omat = (half_idx >= 0) ? m_half_obs[half_idx] : m_gpu_obs;
        if (!direct) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            BiasActParams bp{rows, obs_dim, obs_dim_pad, pnet.has_obs_rms ? 1.0f : 0.0f};
            [enc setBuffer:obs_buf.buf          offset:src_off                      atIndex:0];
            [enc setBuffer:pnet.r_obs_work.buf  offset:pnet.r_obs_work.offset_bytes atIndex:1];
            [enc setBuffer:pnet.rms_mean.buf    offset:pnet.rms_mean.offset_bytes   atIndex:2];
            [enc setBuffer:pnet.rms_inv_std.buf offset:pnet.rms_inv_std.offset_bytes atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            dispatch_2d(enc, gpu_obs_f16 ? pnet.pso_norm_obs_f16 : pnet.pso_norm_obs_f32, obs_dim_pad, rows, 32u, 8u);
            [enc endEncoding];
            obuf = pnet.r_obs_work.buf; ooff = pnet.r_obs_work.offset_bytes; ostride = obs_dim_pad; omat = pnet.m_r_obs_work;
        }
        const size_t elem_off = (half_idx == 1) ? B_half : 0u;
        const bool use_opp_h  = (h2h && half_idx == 1);
        id<MTLBuffer> h_buf   = use_opp_h ? h_state_opp.buf          : h_state.buf;
        size_t        h_off   = use_opp_h ? h_state_opp.offset_bytes : (h_state.offset_bytes + ((!h2h && half_idx == 1) ? half_h_bytes : 0u));
        size_t        h_str   = use_opp_h ? h_opp_stride             : h_layer_stride;
        const Tensor* xf = pnet.encode_rollout_body(
            cmd, obuf, ooff, ostride, omat,
            done_buf.buf, done_buf.offset_bytes + elem_off * sizeof(float),
            h_buf, h_off, h_str,
            h_buf, h_off
        );
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        pnet.encode_rollout_heads_sample(
            enc, xf,
            rng_buf.buf,  rng_buf.offset_bytes  + elem_off * sizeof(Pcg32),
            act_buf.buf,  act_buf.offset_bytes  + elem_off * act_stride * sizeof(uint32_t),
            lp_buf.buf,   lp_buf.offset_bytes   + elem_off * sizeof(float),
            val_buf.buf,  val_buf.offset_bytes  + elem_off * sizeof(float),
            mask_buf.buf, mask_buf.offset_bytes + elem_off * mask_cols,
            has_mask, det
        );
        [enc endEncoding];
    };

    while (ep_rets.size() < cfg.eval_episodes && total_steps < max_steps) {
        @autoreleasepool {
            if (cfg.backend == BackendType::GPU) {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
                for (uint32_t st = 0; st < chunk_steps; ++st) {
                    if (!h2h) {
                        eval_gpu_half(cmd, net, -1, cfg.eval_deterministic);
                    } else {
                        eval_gpu_half(cmd, net,     0, cfg.eval_deterministic);
                        eval_gpu_half(cmd, opp_net, 1, opp_deterministic);
                    }
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setBuffer:env_states.buf   offset:env_states.offset_bytes   atIndex:0];
                    [enc setBuffer:act_buf.buf      offset:act_buf.offset_bytes      atIndex:1];
                    [enc setBuffer:obs_buf.buf      offset:obs_buf.offset_bytes      atIndex:2];
                    [enc setBuffer:rew_buf.buf      offset:rew_buf.offset_bytes      atIndex:3];
                    [enc setBuffer:done_buf.buf     offset:done_buf.offset_bytes     atIndex:4];
                    [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes atIndex:5];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                    [enc setBuffer:mask_buf.buf     offset:mask_buf.offset_bytes     atIndex:7];
                    dispatch_1d(enc, lenv.pso_env_step, gpu_step_threads);
                    [enc endEncoding];
                }
                [cmd commit];
                [cmd waitUntilCompleted];
                total_steps += static_cast<uint64_t>(B) * chunk_steps;
            } else {
                auto launch_half = [&](uint32_t half, const PufferNet& pnet, bool det) -> id<MTLCommandBuffer> {
                    id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
                    const bool direct = !use_fp16 && !pnet.has_obs_rms && (obs_dim == obs_dim_pad);
                    id<MTLBuffer> obuf = obs_buf.buf;
                    size_t ooff = obs_buf.offset_bytes + half * half_obs_bytes;
                    uint32_t ostride = obs_dim;
                    MPSMatrix* omat = m_half_obs[half];
                    if (!direct) {
                        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                        BiasActParams bp{B_half, obs_dim, obs_dim_pad, pnet.has_obs_rms ? 1.0f : 0.0f};
                        [enc setBuffer:obs_buf.buf          offset:ooff                         atIndex:0];
                        [enc setBuffer:pnet.r_obs_work.buf  offset:pnet.r_obs_work.offset_bytes atIndex:1];
                        [enc setBuffer:pnet.rms_mean.buf    offset:pnet.rms_mean.offset_bytes   atIndex:2];
                        [enc setBuffer:pnet.rms_inv_std.buf offset:pnet.rms_inv_std.offset_bytes atIndex:3];
                        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                        dispatch_2d(enc, use_fp16 ? pnet.pso_cast_obs : pnet.pso_norm_obs_f32, obs_dim_pad, B_half, 32u, 8u);
                        [enc endEncoding];
                        obuf = pnet.r_obs_work.buf; ooff = pnet.r_obs_work.offset_bytes; ostride = obs_dim_pad; omat = pnet.m_r_obs_work;
                    }
                    const bool use_opp_h = (h2h && half == 1u);
                    id<MTLBuffer> h_buf  = use_opp_h ? h_state_opp.buf          : h_state.buf;
                    size_t        h_off  = use_opp_h ? h_state_opp.offset_bytes : (h_state.offset_bytes + ((!h2h && half == 1u) ? half_h_bytes : 0u));
                    size_t        h_str  = use_opp_h ? h_opp_stride             : h_layer_stride;
                    const Tensor* xf = pnet.encode_rollout_body(
                        cmd, obuf, ooff, ostride, omat,
                        done_buf.buf, done_buf.offset_bytes + static_cast<size_t>(half) * B_half * sizeof(float),
                        h_buf, h_off, h_str,
                        h_buf, h_off
                    );
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    pnet.encode_rollout_heads_sample(
                        enc, xf,
                        rng_buf.buf,  rng_buf.offset_bytes  + static_cast<size_t>(half) * B_half * sizeof(Pcg32),
                        act_buf.buf,  act_buf.offset_bytes  + static_cast<size_t>(half) * B_half * act_stride * sizeof(uint32_t),
                        lp_buf.buf,   lp_buf.offset_bytes   + static_cast<size_t>(half) * B_half * sizeof(float),
                        val_buf.buf,  val_buf.offset_bytes  + static_cast<size_t>(half) * B_half * sizeof(float),
                        mask_buf.buf, mask_buf.offset_bytes + static_cast<size_t>(half) * B_half * mask_cols,
                        has_mask, det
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
                penv.action_masks   = has_mask ? mask_buf.u8_ptr() : nullptr;
                penv.actor_out_dim  = O;

                if (!h2h) {
                    id<MTLCommandBuffer> cA = launch_half(0, net, cfg.eval_deterministic);
                    [cA waitUntilCompleted];
                    for (uint32_t st = 0; st < chunk_steps; ++st) {
                        id<MTLCommandBuffer> cB = launch_half(1, net, cfg.eval_deterministic);
                        step_cpu_slice(lenv, penv, 0u, B_half);
                        [cB waitUntilCompleted];
                        id<MTLCommandBuffer> nextA = (st + 1u < chunk_steps) ? launch_half(0, net, cfg.eval_deterministic) : nil;
                        step_cpu_slice(lenv, penv, B_half, B_half);
                        if (nextA) [nextA waitUntilCompleted];
                    }
                } else {
                    for (uint32_t st = 0; st < chunk_steps; ++st) {
                        id<MTLCommandBuffer> c0 = launch_half(0, net, cfg.eval_deterministic);
                        id<MTLCommandBuffer> c1 = launch_half(1, opp_net, opp_deterministic);
                        [c1 waitUntilCompleted];
                        (void)c0;
                        step_cpu_slice(lenv, penv, 0u, B);
                    }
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
                for (uint32_t c = 0; c < num_cm; ++c) cm_vals[c].push_back(static_cast<double>(sb->metrics[c][slot]));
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
    res.num_custom_metrics = num_cm;
    for (uint32_t c = 0; c < num_cm; ++c) res.custom_metric_names[c] = espec.custom_metric_names[c];

    if (n_eps > 0) {
        double sum_r = 0.0, sum_l = 0.0;
        double sum_cm[MAX_CUSTOM_METRICS] = {};
        double min_r = ep_rets[0], max_r = ep_rets[0];
        for (size_t i = 0; i < n_eps; ++i) {
            sum_r += ep_rets[i];
            sum_l += ep_lens[i];
            min_r = std::min(min_r, ep_rets[i]);
            max_r = std::max(max_r, ep_rets[i]);
            for (uint32_t c = 0; c < num_cm; ++c) sum_cm[c] += cm_vals[c][i];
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
        for (uint32_t c = 0; c < num_cm; ++c) res.custom_metric_means[c] = sum_cm[c] / static_cast<double>(n_eps);
        res.success     = true;
    }

    std::printf("\n[metalpuffer] Eval %s (%s, %s, %s%s%s%s): %llu episodes in %.3fs (%.0f SPS)\n"
                "  return = %.3f +/- %.3f  [min=%.3f, max=%.3f]  |  mean_len = %.1f",
                espec.name.c_str(),
                (cfg.backend == BackendType::GPU) ? "gpu" : "cpu",
                cfg.eval_deterministic ? "deterministic" : "stochastic",
                use_fp16 ? "fp16" : "fp32",
                net.has_obs_rms ? "+obs_rms" : "",
                net.use_symlog ? "+symlog" : "",
                h2h ? (cfg.eval_opp_path.empty() ? " vs random-policy" : " vs opponent-ckpt") : "",
                static_cast<unsigned long long>(res.episodes),
                res.elapsed_sec, res.eval_sps,
                res.mean_return, res.std_return, res.min_return, res.max_return, res.mean_length);
    for (uint32_t c = 0; c < num_cm; ++c) {
        std::printf("  |  %s=%.3f", res.custom_metric_names[c].c_str(), res.custom_metric_means[c]);
    }
    std::printf("\n");
    return res;
}

} // namespace mp
