#include "metal_ctx.hpp"
#include "algo_opts.hpp"
#include "muon.hpp"
#include "dist.hpp"
#include "rnd.hpp"
#include "replay_inspector.hpp"
#include "kernel_profiler.hpp"
#include "flash_spec.hpp"
#include "cpu_share.hpp"
#include "cpu_mingru.hpp"
#include "live_view.hpp"
#include "jit_megakernel.hpp"
#include "../envs/squared.h"
#include "../envs/snake.h"
#include "../envs/breakout.h"

#import <dispatch/dispatch.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace mp {

namespace {

struct RolloutSlot;
static CpuPpoJob cpu_ppo_job(const RolloutSlot& sl, const Tensor& adv_t, const Tensor& ret_t,
                             const Tensor& perm_t, size_t perm_off, const Tensor& met_t,
                             size_t metrics_off, const PufferNet& pnet, const FlashPpoParams& fp, const PpoLossParams& pp,
                             uint32_t n_gpu, float* row);

struct RolloutSlot {
    Tensor obs;        // GPU+fp16: [T+1, B, obs_dim_pad] half; else [T+1, B, obs_dim] float
    Tensor critic_obs; // Optional CTDE privileged critic obs: [T+1, B, c_obs_cols] (or [1] dummy)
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

    std::vector<MPSMatrix*> obs_mats_full;                  // GPU single-policy direct: [T + 1]
    std::vector<MPSMatrix*> obs_mats_slice[MAX_POLICIES];   // CPU ping-pong halves / self-play / multi-policy: [T + 1]
};

// Samples [n_gpu, pp.N) of a FlashPPO minibatch for CpuPpoShare, read from the buffers the FlashPPO dispatch binds.
static CpuPpoJob cpu_ppo_job(const RolloutSlot& sl, const Tensor& adv_t, const Tensor& ret_t,
                             const Tensor& perm_t, size_t perm_off, const Tensor& met_t,
                             size_t metrics_off, const PufferNet& pnet, const FlashPpoParams& fp, const PpoLossParams& pp,
                             uint32_t n_gpu, float* row) {
    auto at = [](const Tensor& t, size_t offset_bytes) {
        return static_cast<const void*>(static_cast<const uint8_t*>([t.buf contents]) + offset_bytes);
    };
    CpuPpoJob j;
    j.obs          = static_cast<const uint16_t*>(at(sl.obs, sl.obs.offset_bytes));
    j.actions      = at(sl.actions, sl.actions.offset_bytes);
    j.old_logprobs = static_cast<const float*>(at(sl.logprobs, sl.logprobs.offset_bytes));
    j.old_values   = static_cast<const float*>(at(sl.values, sl.values.offset_bytes));
    j.advantages   = static_cast<const float*>(at(adv_t, adv_t.offset_bytes));
    j.returns      = static_cast<const float*>(at(ret_t, ret_t.offset_bytes));
    j.masks        = static_cast<const uint8_t*>(at(sl.masks, sl.masks.offset_bytes));
    j.perm         = static_cast<const uint32_t*>(at(perm_t, perm_off));
    j.weights      = static_cast<const float*>([pnet.weights_arena.buf contents]);
    j.rms_mean     = static_cast<const float*>(at(pnet.rms_mean, pnet.rms_mean.offset_bytes));
    j.rms_inv_std  = static_cast<const float*>(at(pnet.rms_inv_std, pnet.rms_inv_std.offset_bytes));
    j.metrics      = static_cast<const PpoMetricsBuf*>(at(met_t, metrics_off));
    j.fp           = fp;
    j.pp           = pp;
    j.hidden       = pnet.hidden_size;
    j.n_begin      = n_gpu;
    j.n_end        = pp.N;
    j.partial      = row;
    return j;
}

static CpuMinGruJob cpu_mingru_job(const RolloutSlot& sl, const Tensor& perm_t, size_t perm_off,
                                   const Tensor& met_t, size_t metrics_off, const PufferNet& pnet,
                                   const EngineConfig& cfg, const PpoLossParams& pp, uint32_t T, uint32_t B,
                                   uint32_t MB, uint32_t mbi, uint32_t mb_gpu, bool use_rms, float* row) {
    auto at = [](const Tensor& t, size_t offset_bytes) {
        return static_cast<const void*>(static_cast<const uint8_t*>([t.buf contents]) + offset_bytes);
    };
    CpuMinGruJob j{};
    j.obs           = static_cast<const uint16_t*>(at(sl.obs, sl.obs.offset_bytes));
    j.h0_saved      = static_cast<const uint16_t*>(at(sl.h0_saved, sl.h0_saved.offset_bytes));
    j.actions       = at(sl.actions, sl.actions.offset_bytes);
    j.old_logprobs  = static_cast<const float*>(at(sl.logprobs, sl.logprobs.offset_bytes));
    j.old_values    = static_cast<const float*>(at(sl.values, sl.values.offset_bytes));
    j.rewards       = static_cast<const float*>(at(sl.rewards, sl.rewards.offset_bytes));
    j.dones         = static_cast<const float*>(at(sl.dones, sl.dones.offset_bytes));
    j.advantages    = static_cast<const float*>(at(sl.advantages, sl.advantages.offset_bytes));
    j.returns       = static_cast<const float*>(at(sl.returns, sl.returns.offset_bytes));
    j.masks         = static_cast<const uint8_t*>(at(sl.masks, sl.masks.offset_bytes));
    j.perm          = static_cast<const uint32_t*>(at(perm_t, perm_off));
    j.weights       = static_cast<const float*>([pnet.weights_arena.buf contents]);
    j.rms_mean      = static_cast<const float*>(at(pnet.rms_mean, pnet.rms_mean.offset_bytes));
    j.rms_inv_std   = static_cast<const float*>(at(pnet.rms_inv_std, pnet.rms_inv_std.offset_bytes));
    j.metrics       = static_cast<const PpoMetricsBuf*>(at(met_t, metrics_off));
    j.T             = T;
    j.B_total       = B;
    j.MB_total      = MB;
    j.mb_offset     = mbi * MB;
    j.seq_begin     = mb_gpu;
    j.seq_end       = MB;
    j.contiguous    = 0u;
    j.obs_dim       = pnet.obs_dim;
    j.obs_dim_pad   = pnet.obs_dim_pad;
    j.use_obs_rms   = use_rms ? 1u : 0u;
    j.use_bf16      = pnet.use_bf16 ? 1u : 0u;
    j.num_layers    = pnet.num_layers;
    j.gae_recompute = cfg.gae_recompute ? 1u : 0u;
    j.clamp_rewards = cfg.clamp_rewards ? 1u : 0u;
    j.rms_norm      = pnet.rms_norm ? 1u : 0u;
    j.gamma         = cfg.gamma;
    j.gae_lambda    = cfg.gae_lambda;
    j.padded_params = pnet.padded_param_count();
    j.w_enc_off     = static_cast<uint32_t>(pnet.W_enc.offset_bytes    >> 2u);
    j.b_enc_off     = static_cast<uint32_t>(pnet.b_enc.offset_bytes    >> 2u);
    for (uint32_t l = 0; l < pnet.num_layers; ++l) {
        j.w_blk_off[l] = static_cast<uint32_t>(pnet.layers[l].W_blk.offset_bytes >> 2u);
        j.b_blk_off[l] = static_cast<uint32_t>(pnet.layers[l].b_blk.offset_bytes >> 2u);
    }
    j.w_act_off = static_cast<uint32_t>(pnet.W_actor.offset_bytes  >> 2u);
    j.b_act_off = static_cast<uint32_t>(pnet.b_actor.offset_bytes  >> 2u);
    j.w_crt_off = static_cast<uint32_t>(pnet.W_critic.offset_bytes >> 2u);
    j.b_crt_off = static_cast<uint32_t>(pnet.b_critic.offset_bytes >> 2u);
    j.pp        = pp;
    j.partial   = row;
    return j;
}

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16u;
    uint32_t exp  = (h >> 10u) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant != 0u) {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1u; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23u) | (mant << 13u);
        } else {
            bits = sign;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16u) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13u));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | ((mant + 0x00001000u) >> 13u));
}

struct LoadedEnv {
    EnvSpec                     espec{};
    CpuPlugin                   cpu_plugin;
    GpuMetalPlugin              gpu_plugin;
    id<MTLComputePipelineState> pso_env_init   = nil;
    id<MTLComputePipelineState> pso_env_step   = nil;
    id<MTLComputePipelineState> pso_env_render = nil;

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
        } else if (!cfg.env_metal_path.empty()) {
            if (cfg.backend_explicit && cfg.backend == BackendType::CPU) {
                std::fprintf(stderr, "[metalpuffer] WARNING: --env-metal is a GPU Metal plugin; switching backend to gpu\n");
            }
            cfg.backend = BackendType::GPU;
            cfg.env = EnvType::PluginGpu;
            const bool gpu_obs_f16 = cfg.use_fp16;
            if (!gpu_plugin.load(ctx, cfg.env_metal_path, gpu_obs_f16)) return false;
            espec = gpu_plugin.env_spec;
            pso_env_init   = gpu_plugin.pso_init;
            pso_env_step   = gpu_plugin.pso_step;
            pso_env_render = gpu_plugin.pso_render;
        } else {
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
        }
        if (cfg.squash_actions && espec.act_spec.action_type == ACT_CONTINUOUS) {
            espec.act_spec.action_type = ACT_CONTINUOUS_TANH;
        }
        return true;
    }
};

static void init_cpu_envs(const LoadedEnv& lenv, void* states, float* obs0, float* c_obs0,
                          uint8_t* mask0, uint32_t B, uint64_t seed, float difficulty) {
    if (lenv.espec.type == EnvType::PluginCpu) {
        lenv.cpu_plugin.fn_init(states, obs0, c_obs0, mask0, B, seed, difficulty);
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

static void capture_env0(
    const MetalCtx& ctx,
    const LoadedEnv& lenv,
    const Tensor& env_states,
    const Tensor* gpu_rgba_buf,
    float difficulty,
    bool want_plugin_rgba,
    Env0Snapshot& snap
) {
    const EnvSpec& espec = lenv.espec;
    snap.env         = espec.type;
    snap.plugin_name = espec.name;
    snap.has_rgba    = false;
    if (espec.type == EnvType::Squared) {
        if (env_states.raw_ptr) std::memcpy(&snap.sq, env_states.raw_ptr, sizeof(SquaredState));
    } else if (espec.type == EnvType::Snake) {
        if (env_states.raw_ptr) std::memcpy(&snap.sn, env_states.raw_ptr, sizeof(SnakeState));
    } else if (espec.type == EnvType::Breakout) {
        if (env_states.raw_ptr) std::memcpy(&snap.br, env_states.raw_ptr, sizeof(BreakoutState));
    } else if (want_plugin_rgba && espec.has_render) {
        const uint32_t W = MP_RENDER_SIZE, H = MP_RENDER_SIZE;
        snap.rgba.resize(static_cast<size_t>(W) * H * 4u);
        if (espec.type == EnvType::PluginCpu && lenv.cpu_plugin.fn_render && env_states.raw_ptr) {
            lenv.cpu_plugin.fn_render(env_states.raw_ptr, snap.rgba.data(), W, H, difficulty);
            snap.has_rgba = true; snap.rgba_w = W; snap.rgba_h = H;
        } else if (espec.type == EnvType::PluginGpu && lenv.pso_env_render && gpu_rgba_buf) {
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                EnvKernelParams ep{};
                ep.difficulty = difficulty; ep.render_w = W; ep.render_h = H;
                [enc setBuffer:env_states.buf    offset:env_states.offset_bytes    atIndex:0];
                [enc setBuffer:gpu_rgba_buf->buf offset:gpu_rgba_buf->offset_bytes atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                dispatch_2d(enc, lenv.pso_env_render, W, H, 8u, 8u);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            }
            std::memcpy(snap.rgba.data(), gpu_rgba_buf->raw_ptr, snap.rgba.size());
            snap.has_rgba = true; snap.rgba_w = W; snap.rgba_h = H;
        }
    }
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
    uint32_t count       = 0;
    uint32_t next_rep    = 1; // slot 0 stays pinned as the Elo 1000 anchor!
    float    learner_elo = 1000.0f;

    // Zero-copy GPU-private FP16/FP32 opponent pool (eliminates per-iter CPU memcpy + opp_sync GPU kernel!).
    bool                  gpu_pool     = false;
    size_t                f16_stride   = 0;
    size_t                f32_stride   = 0;
    size_t                rms_stride   = 0;
    size_t                rms_half     = 0;
    id<MTLBuffer>         pool_f16_buf = nil;
    id<MTLBuffer>         pool_f32_buf = nil;
    id<MTLBuffer>         pool_rms_buf = nil;
    std::vector<uint32_t> slot_phys;
    uint32_t              stage_phys[2] = {0u, 0u};

    void init(uint32_t max_pool, size_t weight_bytes, uint32_t obs_dim) {
        max_pool = std::max(2u, max_pool);
        slots.resize(max_pool);
        for (auto& s : slots) {
            s.weights.resize(weight_bytes);
            s.rms_mean.resize(obs_dim, 0.0f);
            s.rms_inv_std.resize(obs_dim, 1.0f);
        }
        count       = 0;
        next_rep    = 1;
        learner_elo = 1000.0f;
        gpu_pool    = false;
    }

    void init_gpu_pool(id<MTLDevice> device, const PufferNet& net, uint32_t obs_dim) {
        auto align256 = [](size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); };
        const uint32_t max_pool = static_cast<uint32_t>(slots.size());
        const uint32_t phys_n   = max_pool + 2u;
        f16_stride   = align256(net.weights_f16_arena.total_bytes);
        f32_stride   = align256(net.weights_arena.total_bytes);
        rms_half     = align256(std::max<size_t>(16u, static_cast<size_t>(obs_dim) * sizeof(float)));
        rms_stride   = 2u * rms_half;
        pool_f16_buf = [device newBufferWithLength:static_cast<NSUInteger>(phys_n) * f16_stride options:MTLResourceStorageModePrivate];
        pool_f32_buf = [device newBufferWithLength:static_cast<NSUInteger>(phys_n) * f32_stride options:MTLResourceStorageModePrivate];
        pool_rms_buf = [device newBufferWithLength:static_cast<NSUInteger>(phys_n) * rms_stride options:MTLResourceStorageModePrivate];
        slot_phys.resize(max_pool);
        for (uint32_t i = 0; i < max_pool; ++i) slot_phys[i] = i;
        stage_phys[0] = max_pool;
        stage_phys[1] = max_pool + 1u;
        gpu_pool      = (pool_f16_buf != nil && pool_f32_buf != nil && pool_rms_buf != nil);
    }

    void encode_gpu_copy(id<MTLBlitCommandEncoder> blit, const PufferNet& net, uint32_t phys_idx, uint32_t obs_dim) const {
        [blit copyFromBuffer:net.weights_f16_arena.buf sourceOffset:0
                    toBuffer:pool_f16_buf destinationOffset:static_cast<size_t>(phys_idx) * f16_stride
                        size:net.weights_f16_arena.total_bytes];
        [blit copyFromBuffer:net.weights_arena.buf sourceOffset:0
                    toBuffer:pool_f32_buf destinationOffset:static_cast<size_t>(phys_idx) * f32_stride
                        size:net.weights_arena.total_bytes];
        if (net.has_obs_rms && obs_dim > 0u) {
            const size_t rb   = static_cast<size_t>(obs_dim) * sizeof(float);
            const size_t base = static_cast<size_t>(phys_idx) * rms_stride;
            [blit copyFromBuffer:net.rms_mean.buf    sourceOffset:net.rms_mean.offset_bytes    toBuffer:pool_rms_buf destinationOffset:base            size:rb];
            [blit copyFromBuffer:net.rms_inv_std.buf sourceOffset:net.rms_inv_std.offset_bytes toBuffer:pool_rms_buf destinationOffset:base + rms_half size:rb];
        }
    }

    void commit_gpu_slot0(bool has_rms) {
        count             = 1u;
        next_rep          = 1u;
        auto& dst         = slots[0];
        dst.has_rms       = has_rms;
        dst.elo           = learner_elo;
        dst.wr_ema        = 0.5;
        dst.matches       = 0;
        dst.iter_id       = 0u;
    }

    void commit_gpu_stage(uint32_t parity, bool has_rms, uint32_t iter_id) {
        uint32_t idx = (count < slots.size()) ? count++ : next_rep;
        if (idx >= slots.size()) idx = 1u;
        if (count >= slots.size()) next_rep = (idx + 1u < slots.size()) ? (idx + 1u) : 1u;
        std::swap(slot_phys[idx], stage_phys[parity & 1u]);
        auto& dst   = slots[idx];
        dst.has_rms = has_rms;
        dst.elo     = learner_elo;
        dst.wr_ema  = 0.5;
        dst.matches = 0;
        dst.iter_id = iter_id;
    }

    void snapshot(const PufferNet& net, uint32_t iter_id) {
        snapshot_from(net.weights_arena.buf.contents,
                      net.has_obs_rms ? net.rms_mean.host_ptr : nullptr,
                      net.has_obs_rms ? net.rms_inv_std.host_ptr : nullptr, iter_id);
    }

    // Snapshot from a copy of the learner's FP32 weights arena; rms_* are null when the net has no obs norm.
    void snapshot_from(const void* weights, const float* rms_mean, const float* rms_inv_std, uint32_t iter_id) {
        uint32_t idx = (count < slots.size()) ? count++ : next_rep;
        if (idx >= slots.size()) idx = 1;
        if (count >= slots.size()) next_rep = (idx + 1u < slots.size()) ? (idx + 1u) : 1u;
        auto& dst = slots[idx];
        std::memcpy(dst.weights.data(), weights, dst.weights.size());
        dst.has_rms = (rms_mean != nullptr && rms_inv_std != nullptr);
        if (dst.has_rms) {
            std::memcpy(dst.rms_mean.data(),    rms_mean,    dst.rms_mean.size() * sizeof(float));
            std::memcpy(dst.rms_inv_std.data(), rms_inv_std, dst.rms_inv_std.size() * sizeof(float));
        }
        dst.elo     = learner_elo;
        dst.wr_ema  = 0.5;
        dst.matches = 0;
        dst.iter_id = iter_id;
    }

    uint32_t sample_opponent(Pcg32* rng) const {
        if (count <= 1u) return 0u;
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
        if (gpu_pool) {
            const size_t phys = static_cast<size_t>(slot_phys[idx]);
            opp_net.bind_external_weights(pool_f16_buf, phys * f16_stride,
                                          pool_f32_buf, phys * f32_stride,
                                          pool_rms_buf, phys * rms_stride, phys * rms_stride + rms_half,
                                          src.has_rms);
            return;
        }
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
// PPO Training Engine:
// GPU Single-CmdBuf, CPU UMA Ping-Pong, Asymmetric CTDE Critic, Self-Play League,
// Heterogeneous Multi-Policy Co-Evolution, KL-Anchored PPO & Auto-Curriculum
// ============================================================================
TrainResult run_ppo_training(const MetalCtx& ctx, const EngineConfig& cfg_in) {
    TrainResult result{};
    EngineConfig cfg = cfg_in;

    LoadedEnv lenv;
    if (!lenv.load(ctx, cfg)) return result;
    const EnvSpec& espec = lenv.espec;

    const uint32_t K_agents = std::max(1u, espec.agents_per_env);
    if (cfg.self_play && K_agents != 2u) {
        std::fprintf(stderr, "[metalpuffer] ERROR: --self-play requires a 2-agent environment (agents_per_env=2), got %u\n", K_agents);
        return result;
    }
    if (cfg.num_policies > 1u) {
        if (cfg.self_play) {
            std::fprintf(stderr, "[metalpuffer] ERROR: cannot combine --self-play and --num-policies > 1\n");
            return result;
        }
        if (cfg.num_policies > MAX_POLICIES || cfg.num_policies != K_agents) {
            std::fprintf(stderr, "[metalpuffer] ERROR: --num-policies %u must equal agents_per_env (%u) and be <= %u\n",
                         cfg.num_policies, K_agents, MAX_POLICIES);
            return result;
        }
    }
    const uint32_t num_pols  = cfg.self_play ? 1u : std::max(1u, cfg.num_policies);
    const bool     self_play = cfg.self_play;
    const bool     multi_pol = (num_pols > 1u);
    if ((self_play || multi_pol) && cfg.async_mode) {
        std::fprintf(stderr, "[metalpuffer] WARNING: disabling --async in self-play / multi-policy mode\n");
        cfg.async_mode = false;
    }

    const uint32_t b_align = (cfg.backend == BackendType::CPU || self_play) ? (2u * K_agents) : K_agents;
    cfg.num_envs = align_num_envs(cfg.num_envs, b_align);

    const bool       has_mask     = espec.has_action_mask;
    const uint32_t   c_obs_dim    = espec.critic_obs_dim;
    const uint32_t   c_obs_pad    = (c_obs_dim > 0u) ? ((c_obs_dim + 3u) & ~3u) : 0u;
    const bool       has_cobs     = (c_obs_dim > 0u);
    const bool       use_fp16     = cfg.use_fp16;
    const bool       gpu_obs_f16  = (cfg.backend == BackendType::GPU) && use_fp16;
    const ActionSpec act_spec     = espec.act_spec;
    const uint32_t   B            = cfg.num_envs;
    const uint32_t   B_half       = B / 2u;
    const uint32_t   B_slice      = self_play ? B_half : (B / num_pols);
    const uint32_t   B_train      = B_slice;
    if (cfg.num_minibatches == 0) cfg.num_minibatches = 1;
    if (B_train < cfg.num_minibatches) cfg.num_minibatches = B_train;
    while (B_train % cfg.num_minibatches != 0 && cfg.num_minibatches > 1) cfg.num_minibatches--;

    const uint32_t   T            = cfg.bptt_horizon;
    const uint32_t   H            = (cfg.hidden_size + 3u) & ~3u;
    const uint32_t   L            = std::min(cfg.num_layers, MAX_LAYERS);
    const uint32_t   R_loop       = (cfg.arch_type == ARCH_MLP) ? std::clamp(cfg.loop_depth == 0u ? 1u : cfg.loop_depth, 1u, MAX_LOOP_DEPTH) : 1u;
    const uint32_t   O            = act_spec.actor_out_dim;
    const uint32_t   O_pad        = (O + 3u) & ~3u;
    const uint32_t   act_stride   = act_spec.action_stride();
    const uint32_t   obs_dim      = espec.obs_dim;
    const uint32_t   obs_dim_pad  = (obs_dim + 3u) & ~3u;
    const uint32_t   MB           = B_train / cfg.num_minibatches;
    const uint32_t   N_mb         = T * MB;
    const uint32_t   steps_per_iter = B * T;
    // Counted steps whose samples the learner(s) train on: every policy trains on its own B_train slice.
    // Self-play counts the frozen opponent's steps too, so only half of steps_per_iter is trained.
    const uint64_t   trained_steps_per_iter = static_cast<uint64_t>(num_pols) * B_train * T;
    const uint32_t   total_iters  = static_cast<uint32_t>((cfg.total_steps + steps_per_iter - 1ULL) / steps_per_iter);
    const uint32_t   total_updates_per_iter = cfg.update_epochs * cfg.num_minibatches;
    const size_t     h_elem_bytes = use_fp16 ? sizeof(uint16_t) : sizeof(float);

    const uint32_t   conv_c       = (cfg.obs_c > 0u) ? cfg.obs_c : espec.obs_c;
    const uint32_t   conv_h       = (cfg.obs_c > 0u) ? cfg.obs_h : espec.obs_h;
    const uint32_t   conv_w       = (cfg.obs_c > 0u) ? cfg.obs_w : espec.obs_w;
    const ConvSpec   conv_spec    = ConvSpec::make(obs_dim, conv_c, conv_h, conv_w);

    const uint32_t   ent_ego      = cfg.entity_obs_explicit ? cfg.entity_ego : espec.entity_ego;
    const uint32_t   ent_max      = cfg.entity_obs_explicit ? cfg.entity_max : espec.entity_max;
    const uint32_t   ent_dim      = cfg.entity_obs_explicit ? cfg.entity_dim : espec.entity_dim;
    const EntitySpec entity_spec  = conv_spec.enabled()
        ? EntitySpec::make(obs_dim, 0u, 0u, 0u)
        : EntitySpec::make(obs_dim, ent_ego, ent_max, ent_dim, cfg.entity_embed, cfg.entity_heads, cfg.entity_self_attn);

    const bool use_kl_ref = (!cfg.kl_ref_path.empty() && cfg.kl_coef > 0.0f);
    const bool use_curr   = !cfg.curriculum_metric.empty();
    int32_t curr_metric_idx = -1; // -1 = ep_return, >=0 = custom_metrics[idx]
    if (use_curr && cfg.curriculum_metric != "return") {
        for (uint32_t c = 0; c < espec.num_custom_metrics; ++c) {
            if (espec.custom_metric_names[c] == cfg.curriculum_metric) { curr_metric_idx = static_cast<int32_t>(c); break; }
        }
    }
    float cur_difficulty = std::clamp(cfg.difficulty, 0.0f, 1.0f);
    uint32_t curr_cooldown_iter = 0u;

    if (!cfg.quiet && (espec.type == EnvType::PluginCpu || espec.type == EnvType::PluginGpu ||
                       conv_spec.enabled() || entity_spec.enabled() || has_mask || has_cobs || cfg.use_symlog ||
                       self_play || multi_pol || use_kl_ref || use_curr || cfg.target_kl > 0.0f ||
                       cfg.rnd_coef > 0.0f || cfg.arch_type == ARCH_MLP)) {
        const std::string fe_desc = entity_spec.enabled() ? entity_spec.describe() : conv_spec.describe();
        const std::string loop_tag = (R_loop > 1u) ? (",R=" + std::to_string(R_loop)) : "";
        std::printf("[metalpuffer] Env '%s': arch=%s(L=%u%s,H=%u) | obs=%u%s (%s) | action=%s%s | agents/env=%u | obs_rms=%s | symlog=%s%s%s%s%s%s\n",
                    espec.name.c_str(),
                    (cfg.arch_type == ARCH_MLP) ? "mlp" : "mingru", L, loop_tag.c_str(), H,
                    obs_dim,
                    has_cobs ? ("+ctde(" + std::to_string(c_obs_dim) + ")").c_str() : "",
                    fe_desc.c_str(),
                    act_spec.describe().c_str(), has_mask ? "+mask" : "",
                    K_agents, cfg.use_obs_rms ? "on" : "off",
                    cfg.use_symlog ? "on" : "off",
                    self_play ? " | SELF-PLAY LEAGUE" : (multi_pol ? (" | CO-EVOLVE x" + std::to_string(num_pols)).c_str() : ""),
                    use_kl_ref ? (" | KL-REF=" + std::to_string(cfg.kl_coef)).c_str() : "",
                    use_curr ? (" | CURR=" + cfg.curriculum_metric).c_str() : "",
                    (cfg.target_kl > 0.0f) ? (" | TARGET-KL=" + std::to_string(cfg.target_kl)).c_str() : "",
                    (cfg.rnd_coef > 0.0f) ? (" | RND=" + std::to_string(cfg.rnd_coef)).c_str() : "");
    }

    // 1. Initialize Learner PufferNet(s) + Optional Frozen Opponent / KL Reference (GPU-Private Arenas!)
    const uint32_t rollout_batch = (cfg.backend == BackendType::CPU && !self_play && !multi_pol) ? B_half : B_slice;
    if (cfg.hl_gauss) {
        const bool hl_ok = use_fp16 && !cfg.use_bf16 && cfg.arch_type == ARCH_MINGRU && H == 32u &&
                           L <= MAX_LAYERS && !conv_spec.enabled() && !entity_spec.enabled() && !has_cobs &&
                           !self_play && !multi_pol && !use_kl_ref && !cfg.use_symlog &&
                           !mp_is_continuous(act_spec.action_type) && O >= 1u && O <= 8u &&
                           (T == 8u || T == 16u || T == 32u || T == 64u) && ((obs_dim_pad % 8u) == 0u);
        if (!hl_ok) {
            std::fprintf(stderr, "[metalpuffer] %s\n", hl_gauss_shape_note().c_str());
            return result;
        }
        cfg.fused_rollout   = true;
        cfg.fused_train_fwd = true;
        if (L >= 1u && L <= 4u) cfg.fused_scan = true;
        cfg.fused_heads     = true;
    }

    PufferNet nets[MAX_POLICIES];
    for (uint32_t p = 0; p < num_pols; ++p) {
        nets[p].init(ctx, obs_dim, H, L, act_spec, rollout_batch, T, MB,
                     cfg.seed + static_cast<uint64_t>(p) * 1337ULL,
                     use_fp16, false, conv_spec, cfg.use_symlog, c_obs_dim, cfg.arch_type, true, entity_spec,
                     R_loop, cfg.hl_gauss);
    }
    PufferNet& net = nets[0];
    if (cfg.m4_maxout) {
        cfg.fused_env_rollout = true;
        if (!net.is_mlp()) {
            cfg.fused_rollout   = true;
            cfg.fused_train_fwd = true;
            cfg.fused_train_bwd = true;
            cfg.fused_gather    = true;
            cfg.fused_scan      = true;
            cfg.fused_heads     = true;
            cfg.cpu_mingru      = true;
        }
    }
    if (cfg.fused_env_rollout && !net.is_mlp() && net.can_fuse_rollout()) {
        cfg.fused_rollout = true;
    }
    if (cfg.fused_rollout) {
        for (uint32_t p = 0; p < num_pols; ++p) {
            if (!nets[p].can_fuse_rollout()) {
                std::fprintf(stderr, "[metalpuffer] %s\n", fused_rollout_shape_note().c_str());
                return result;
            }
            nets[p].fused_rollout = true;
        }
    }
    if (cfg.fused_train_fwd) {
        for (uint32_t p = 0; p < num_pols; ++p) {
            if (!nets[p].can_fuse_train_fwd()) {
                std::fprintf(stderr, "[metalpuffer] %s\n", fused_train_fwd_shape_note().c_str());
                return result;
            }
            nets[p].fused_train_fwd = true;
        }
    }
    if (cfg.fused_train_bwd) {
        for (uint32_t p = 0; p < num_pols; ++p) {
            if (!nets[p].can_fuse_train_bwd()) {
                std::fprintf(stderr, "[metalpuffer] %s\n", fused_train_bwd_shape_note().c_str());
                return result;
            }
            nets[p].fused_train_bwd = true;
        }
    }
    if (cfg.fused_scan) {
        for (uint32_t p = 0; p < num_pols; ++p) {
            if (!nets[p].can_fuse_fast_scan()) {
                std::fprintf(stderr, "[metalpuffer] %s\n", fused_train_shape_note("--fused-scan").c_str());
                return result;
            }
            nets[p].fused_scan = true;
        }
    }
    if (cfg.fused_heads) {
        if (!cfg.fused_train_fwd && !cfg.fused_scan) {
            std::fprintf(stderr, "[metalpuffer] %s\n", fused_heads_shape_note().c_str());
            return result;
        }
        for (uint32_t p = 0; p < num_pols; ++p) {
            if (!nets[p].can_fuse_heads() || !cfg.kl_ref_path.empty()) {
                std::fprintf(stderr, "[metalpuffer] %s\n", fused_heads_shape_note().c_str());
                return result;
            }
            nets[p].fused_heads = true;
        }
    }
    if (cfg.rms_norm) {
        for (uint32_t p = 0; p < num_pols; ++p) {
            if (cfg.use_bf16 || !nets[p].can_fuse_fast_scan() || !nets[p].can_fuse_heads() || !cfg.kl_ref_path.empty()) {
                std::fprintf(stderr, "[metalpuffer] %s\n", rms_norm_shape_note().c_str());
                return result;
            }
            nets[p].rms_norm = true;
        }
    }
    if (cfg.use_bf16) {
        for (uint32_t p = 0; p < num_pols; ++p) {
            if (!nets[p].can_fuse_rollout() || !nets[p].can_fuse_fast_scan() || !nets[p].can_fuse_heads() ||
                !nets[p].enable_bf16(ctx)) {
                std::fprintf(stderr, "[metalpuffer] --bf16 requires Apple9 Metal 3.1+ bfloat on H=32 MinGRU with "
                                     "plain encoder, shared critic, and sequences of 8, 16, 32 or 64 steps.\n");
                return result;
            }
        }
    }
    if (cfg.init_mode == InitMode::Uniform) {
        for (uint32_t p = 0; p < num_pols; ++p) {
            if (!nets[p].init_weights_uniform(cfg.seed + static_cast<uint64_t>(p) * 1337ULL)) {
                std::fprintf(stderr, "[metalpuffer] --init uniform is written for the plain encoder only, not for "
                                     "conv, entity or critic-observation networks\n");
                return result;
            }
            if (use_fp16) nets[p].sync_weights_to_fp16(ctx);
        }
    }

    if (!cfg.load_path.empty()) {
        if (!nets[0].load_checkpoint(cfg.load_path)) return result;
        if (use_fp16) nets[0].sync_weights_to_fp16(ctx);
        for (uint32_t p = 1; p < num_pols; ++p) {
            std::string ppath = cfg.load_path + ".p" + std::to_string(p);
            CheckpointHeader phdr{};
            if (PufferNet::peek_checkpoint(ppath, phdr) && nets[p].load_checkpoint(ppath)) {
                if (use_fp16) nets[p].sync_weights_to_fp16(ctx);
            }
        }
    }
    const bool use_rms = cfg.use_obs_rms || net.has_obs_rms;
    if (cfg.fused_gather) {
        const bool plain_copy = gpu_obs_f16 && !use_rms && net.enc_in_pad == obs_dim_pad;
        if (!(cfg.fused_train_fwd || cfg.fused_scan) || !plain_copy || self_play || multi_pol || !cfg.kl_ref_path.empty()) {
            std::fprintf(stderr, "[metalpuffer] %s\n", fused_gather_note().c_str());
            return result;
        }
    }
    for (uint32_t p = 0; p < num_pols; ++p) nets[p].has_obs_rms = use_rms;

    // GPU self-play runs in the pipelined loop: the CPU loads the next iteration's opponent while the GPU still
    // runs the current one, so opponents alternate between two nets by iteration parity (no CPU/GPU race).
    const bool sp_pipelined = self_play && cfg.backend == BackendType::GPU && !cfg.async_mode;
    PufferNet opp_nets[2];
    PufferNet* opp_cur = &opp_nets[0];
    SelfPlayPool sp_pool;
    if (self_play) {
        for (uint32_t k = 0; k < (sp_pipelined ? 2u : 1u); ++k) {
            opp_nets[k].init(ctx, obs_dim, H, L, act_spec, B_half, 0u, 0u, cfg.seed + 999ULL, use_fp16, false, conv_spec, net.use_symlog, c_obs_dim, cfg.arch_type, true, entity_spec, R_loop);
            if (cfg.fused_rollout && opp_nets[k].can_fuse_rollout()) opp_nets[k].fused_rollout = true;
            if (cfg.rms_norm) opp_nets[k].rms_norm = true;
            if (cfg.use_bf16) opp_nets[k].enable_bf16(ctx);
        }
        sp_pool.init(cfg.sp_pool_size, net.weights_arena.total_bytes, obs_dim);
        const bool has_fe_sp = conv_spec.enabled() || entity_spec.enabled();
        const bool sp_gpu_fused = sp_pipelined && use_fp16 && !has_fe_sp && !has_cobs &&
                                  ((net.is_mlp() && net.can_fused_mlp_rollout()) ||
                                   (!net.is_mlp() && net.fused_rollout && net.can_fuse_rollout()));
        if (sp_gpu_fused) sp_pool.init_gpu_pool(ctx.device, net, obs_dim);
    }

    PufferNet ref_net;
    if (use_kl_ref) {
        CheckpointHeader rhdr{};
        uint32_t ref_arch = cfg.arch_type;
        uint32_t ref_loop = R_loop;
        EntitySpec ref_ent = entity_spec;
        if (PufferNet::peek_checkpoint(cfg.kl_ref_path, rhdr)) {
            ref_arch = rhdr.arch_type;
            ref_loop = (rhdr.loop_depth > 0u) ? rhdr.loop_depth : 1u;
            ref_ent = EntitySpec::make(rhdr.obs_dim, rhdr.entity_ego, rhdr.entity_max, rhdr.entity_dim,
                                       rhdr.entity_embed > 0u ? rhdr.entity_embed : 64u,
                                       rhdr.entity_heads > 0u ? rhdr.entity_heads : 4u,
                                       rhdr.entity_self_attn != 0u);
        }
        ref_net.init(ctx, obs_dim, H, L, act_spec, 0u, T, MB, cfg.seed + 555ULL, use_fp16, false, conv_spec, net.use_symlog, 0u, ref_arch, true, ref_ent, ref_loop);
        if (!ref_net.load_checkpoint(cfg.kl_ref_path)) {
            std::fprintf(stderr, "[metalpuffer] ERROR: failed to load --kl-ref checkpoint '%s'\n", cfg.kl_ref_path.c_str());
            return result;
        }
        if (use_fp16) ref_net.sync_weights_to_fp16(ctx);
    }

    // The CPU trains part of each FlashPPO minibatch (cpu_share.hpp). MP_CPU_SHARE: unset or "auto" balances the
    // split, a fraction in (0, 1) fixes the CPU's part, 0 turns the CPU share off.
    const float cpu_share_cfg = [] {
        const char* v = std::getenv("MP_CPU_SHARE");
        if (v == nullptr || std::strcmp(v, "auto") == 0) return -1.0f;
        return std::max(0.0f, std::strtof(v, nullptr));
    }();
    const bool cpu_share_wanted = (cpu_share_cfg != 0.0f) && (cfg.backend == BackendType::GPU) && !cfg.async_mode &&
                                  cfg.dist_master.empty() && (num_pols == 1u) && gpu_obs_f16 && net.can_flash_ppo() &&
                                  !use_kl_ref && flash_ppo_allowed(cfg);
    const bool cpu_mingru_wanted = cfg.cpu_mingru && (cpu_share_cfg != 0.0f) && (cfg.backend == BackendType::GPU) &&
                                   !cfg.async_mode && cfg.dist_master.empty() && (num_pols == 1u) && !self_play &&
                                   gpu_obs_f16 && net.fused_heads && net.can_fuse_heads() &&
                                   (!cfg.adv_norm || !cfg.gae_recompute) &&
                                   !use_kl_ref && net.enc_in_pad == obs_dim_pad && net.num_layers >= 1u;
    // Deferred samples use the next iteration's weights. Keep self-play updates in step by
    // default unless --vtrace-lag applies off-policy importance correction.
    const char* lag_env = std::getenv("MP_CPU_LAG");
    const bool cpu_lag_cfg = cpu_share_wanted && !cfg.gae_recompute &&
                             (lag_env ? std::strcmp(lag_env, "1") == 0 : (!self_play || cfg.vtrace_lag));
    const char* mg_lag_env = std::getenv("MP_MINGRU_LAG");
    const bool mg_lag_cfg = cpu_mingru_wanted && (mg_lag_env ? std::strcmp(mg_lag_env, "1") == 0 : (!self_play || cfg.vtrace_lag));
    const bool zc_slots_wanted = (cfg.backend == BackendType::GPU) && !cfg.async_mode && !(cfg.rnd_coef > 0.0f);
    const uint32_t num_slots = zc_slots_wanted ? ((cpu_lag_cfg || mg_lag_cfg) ? 3u : 2u)
                                               : ((cfg.async_mode || cpu_lag_cfg || mg_lag_cfg) ? 2u : 1u);

    // 2. Register and finalize Static Contiguous Rollout Arenas:
    //    - gpu_rollout_arena (MTLResourceStorageModePrivate): GPU-private lossless compression!
    //    - shared_io_arena   (MTLResourceStorageModeShared):  Zero-copy CPU/GPU I/O only.
    Arena gpu_rollout_arena;
    Arena shared_io_arena;
    Arena& env_io_arena = (cfg.backend == BackendType::CPU) ? shared_io_arena : gpu_rollout_arena;
    const bool env_states_shared = (cfg.backend == BackendType::CPU) || (cfg.web_port > 0u);

    RolloutSlot slots[3];
    const uint32_t slot_obs_cols  = gpu_obs_f16 ? obs_dim_pad : obs_dim;
    const uint32_t slot_cobs_cols = has_cobs ? (gpu_obs_f16 ? c_obs_pad : c_obs_dim) : 1u;
    const size_t   slot_obs_elem  = gpu_obs_f16 ? sizeof(uint16_t) : sizeof(float);
    const uint32_t mask_cols      = has_mask ? O : 1u;

    for (uint32_t s = 0; s < num_slots; ++s) {
        env_io_arena.reg(slots[s].obs,             {T + 1u, B, slot_obs_cols}, slot_obs_elem);
        env_io_arena.reg(slots[s].critic_obs,      {has_cobs ? (T + 1u) : 1u, has_cobs ? B : 1u, slot_cobs_cols}, slot_obs_elem);
        env_io_arena.reg(slots[s].masks,           {T + 1u, B, mask_cols},     sizeof(uint8_t));
        env_io_arena.reg(slots[s].actions,         {T, B, act_stride},         sizeof(uint32_t));
        gpu_rollout_arena.reg(slots[s].logprobs,   {T, B});
        gpu_rollout_arena.reg(slots[s].values,     {T, B});
        env_io_arena.reg(slots[s].rewards,         {T, B});
        env_io_arena.reg(slots[s].dones,           {T + 1u, B});
        gpu_rollout_arena.reg(slots[s].last_value, {B});
        gpu_rollout_arena.reg(slots[s].advantages, {T, B});
        gpu_rollout_arena.reg(slots[s].returns,    {T, B});
        gpu_rollout_arena.reg(slots[s].h0_saved,   {L, B, H}, h_elem_bytes);
    }

    Tensor h_state, h_boot, policy_rngs, env_states, stats_tensor, gpu_rgba_buf;
    Tensor cpu_terminals, cpu_truncations;
    Tensor perm_tensor[2];
    Tensor metrics_array[2];
    Tensor mb_actions, mb_logprobs, mb_values, mb_dones, mb_adv, mb_ret, mb_masks;
    Tensor adv_partials, ppo_partials, norm_partials;

    gpu_rollout_arena.reg(h_state, {L, B, H}, h_elem_bytes);
    gpu_rollout_arena.reg(h_boot,  {L, B, H}, h_elem_bytes);
    gpu_rollout_arena.reg_bytes(policy_rngs,  static_cast<size_t>(B) * sizeof(Pcg32));
    (env_states_shared ? shared_io_arena : gpu_rollout_arena).reg_bytes(env_states, static_cast<size_t>(B) * espec.state_bytes);
    shared_io_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf));
    if (espec.type == EnvType::PluginGpu && espec.has_render && cfg.web_port > 0u) {
        shared_io_arena.reg_bytes(gpu_rgba_buf, static_cast<size_t>(MP_RENDER_SIZE) * MP_RENDER_SIZE * 4u);
    }
    if (cfg.backend == BackendType::CPU) {
        shared_io_arena.reg(cpu_terminals,   {B}, sizeof(uint8_t));
        shared_io_arena.reg(cpu_truncations, {B}, sizeof(uint8_t));
    }

    for (int k = 0; k < 2; ++k) {
        shared_io_arena.reg(perm_tensor[k], {num_pols, cfg.update_epochs, B_train}, sizeof(uint32_t));
        shared_io_arena.reg_bytes(metrics_array[k], static_cast<size_t>(num_pols) * total_updates_per_iter * sizeof(PpoMetricsBuf));
    }
    gpu_rollout_arena.reg(mb_actions,  {N_mb, act_stride}, sizeof(uint32_t));
    gpu_rollout_arena.reg(mb_logprobs, {N_mb});
    gpu_rollout_arena.reg(mb_values,   {N_mb});
    gpu_rollout_arena.reg(mb_dones,    {N_mb});
    gpu_rollout_arena.reg(mb_adv,      {N_mb});
    gpu_rollout_arena.reg(mb_ret,      {N_mb});
    gpu_rollout_arena.reg(mb_masks,    {has_mask ? N_mb : 1u, mask_cols}, sizeof(uint8_t));
    gpu_rollout_arena.reg(adv_partials,  {64u * 3u});
    gpu_rollout_arena.reg(ppo_partials,  {128u * 21u});
    gpu_rollout_arena.reg(norm_partials, {128u});

    gpu_rollout_arena.finalize(ctx.device, "rollout_gpu", !(cpu_share_wanted || cpu_mingru_wanted));
    shared_io_arena.finalize(ctx.device, "rollout_io", false);
    stats_tensor.ptr<EpisodeStatsBuf>()->num_metrics = espec.num_custom_metrics;
    for (int k = 0; k < 2; ++k) {
        PpoMetricsBuf* mb = metrics_array[k].ptr<PpoMetricsBuf>();
        for (uint32_t i = 0; i < num_pols * total_updates_per_iter; ++i) {
            mb[i].adv_mean    = 0.0f;
            mb[i].adv_inv_std = 1.0f;
        }
    }

    const size_t step_obs_bytes   = static_cast<size_t>(B) * slot_obs_cols * slot_obs_elem;
    const size_t slice_obs_bytes  = static_cast<size_t>(rollout_batch) * slot_obs_cols * slot_obs_elem;
    const size_t step_cobs_bytes  = has_cobs ? (static_cast<size_t>(B) * slot_cobs_cols * slot_obs_elem) : 0u;
    const size_t slice_cobs_bytes = has_cobs ? (static_cast<size_t>(rollout_batch) * slot_cobs_cols * slot_obs_elem) : 0u;
    const size_t step_mask_bytes  = static_cast<size_t>(B) * mask_cols;
    const bool gpu_direct_obs     = !use_rms && (gpu_obs_f16 || obs_dim == obs_dim_pad);
    const bool cpu_direct_obs     = !use_fp16 && !use_rms && (obs_dim == obs_dim_pad);
    const uint32_t num_roll_slices = self_play ? 2u : ((cfg.backend == BackendType::CPU && !multi_pol) ? 2u : num_pols);

    const bool has_frontend = conv_spec.enabled() || entity_spec.enabled();
    for (uint32_t s = 0; s < num_slots; ++s) {
        if (cfg.backend == BackendType::GPU && gpu_direct_obs && !has_frontend) {
            MPSDataType odt = gpu_obs_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
            if (num_roll_slices == 1u) {
                slots[s].obs_mats_full.resize(T + 1u);
                for (uint32_t t = 0; t <= T; ++t) {
                    slots[s].obs_mats_full[t] = make_mps_matrix(slots[s].obs, B, slot_obs_cols, t * step_obs_bytes, odt);
                }
            } else {
                for (uint32_t sl_i = 0; sl_i < num_roll_slices; ++sl_i) {
                    slots[s].obs_mats_slice[sl_i].resize(T + 1u);
                    for (uint32_t t = 0; t <= T; ++t) {
                        slots[s].obs_mats_slice[sl_i][t] = make_mps_matrix(
                            slots[s].obs, rollout_batch, slot_obs_cols, t * step_obs_bytes + sl_i * slice_obs_bytes, odt);
                    }
                }
            }
        } else if (cfg.backend == BackendType::CPU && cpu_direct_obs && !has_frontend) {
            for (uint32_t sl_i = 0; sl_i < num_roll_slices; ++sl_i) {
                slots[s].obs_mats_slice[sl_i].resize(T + 1u);
                for (uint32_t t = 0; t <= T; ++t) {
                    slots[s].obs_mats_slice[sl_i][t] = make_mps_matrix(
                        slots[s].obs, rollout_batch, obs_dim, t * step_obs_bytes + sl_i * slice_obs_bytes, MPSDataTypeFloat32);
                }
            }
        }
    }

    // Cache PSOs
    id<MTLComputePipelineState> pso_copy_f32    = ctx.pso("copy_f32");
    id<MTLComputePipelineState> pso_copy_f16    = ctx.pso("copy_f16");
    id<MTLComputePipelineState> pso_copy_u8     = ctx.pso("copy_u8");
    id<MTLComputePipelineState> pso_fill_f32    = ctx.pso("fill_f32");
    id<MTLComputePipelineState> pso_rng_init    = ctx.pso("policy_rng_init");
    id<MTLComputePipelineState> pso_gae         = ctx.pso(cfg.clamp_rewards ? "gae_compute_clamped" : "gae_compute");
    id<MTLComputePipelineState> pso_gae_mb      = ctx.pso("gae_minibatch");
    id<MTLComputePipelineState> pso_g_obs       = ctx.pso(gpu_obs_f16 ? "gather_minibatch_obs_f16"
                                                                      : (use_fp16 ? "gather_minibatch_obs_f32_to_f16"
                                                                                  : "gather_minibatch_obs"));
    id<MTLComputePipelineState> pso_g_scal      = ctx.pso("gather_minibatch_scalars");
    id<MTLComputePipelineState> pso_g_h0        = ctx.pso(use_fp16 ? "gather_minibatch_h0_f16" : "gather_minibatch_h0");
    id<MTLComputePipelineState> pso_g_masks     = ctx.pso("gather_minibatch_masks");
    id<MTLComputePipelineState> pso_adv_p1      = ctx.pso("adv_stats_p1");
    id<MTLComputePipelineState> pso_adv_perm_p1 = ctx.pso("adv_stats_perm_p1");
    id<MTLComputePipelineState> pso_adv_p2      = ctx.pso("adv_stats_p2");
    // A FlashPPO minibatch is the whole batch in rollout order when one learner trains on a single minibatch.
    const bool flash_contiguous = (cfg.num_minibatches == 1u && !self_play && !multi_pol);
    const char* flash_kernel = net.flash_ppo_kernel();
    id<MTLComputePipelineState> pso_flash_ppo     = ctx.pso(flash_kernel);
    id<MTLComputePipelineState> pso_flash_val_fwd = ctx.pso("flash_ppo_val_fwd_h64_f16");
    // Specialize when every policy trains with the same flags (the pipeline is shared across policies).
    bool flash_symlog_uniform = true;
    for (uint32_t p = 1; p < num_pols; ++p) flash_symlog_uniform = flash_symlog_uniform && (nets[p].use_symlog == net.use_symlog);
    if (net.hidden_size == 64u && net.can_flash_ppo() && flash_symlog_uniform && std::getenv("MP_DISABLE_FLASH") == nullptr) {
        FlashSpec spec;
        spec.obs_dim_pad     = obs_dim_pad;
        spec.actor_out_dim   = O;
        spec.minibatch       = MB;
        spec.loop_depth      = net.loop_depth;
        spec.contiguous      = flash_contiguous;
        spec.use_obs_rms     = use_rms;
        spec.use_symlog      = net.use_symlog;
        spec.use_action_mask = has_mask;
        spec.lane_loss       = flash_lane_loss(act_spec);
        spec.adv_contiguous  = cfg.gae_recompute;
        spec.use_w_trans     = (net.w_enc_t_f16_off != 0u) && ((obs_dim_pad > 64u) || (std::getenv("MP_FLASH_2TG") != nullptr));
        spec.pin_wblk_k128   = (std::getenv("MP_FLASH_2TG") == nullptr);
        if (auto specialized = flash_ppo_h64_specialized(ctx, spec, &flash_kernel)) pso_flash_ppo = specialized;
        if (id<MTLComputePipelineState> val_spec = flash_val_fwd_h64_specialized(ctx, spec)) pso_flash_val_fwd = val_spec;
    }
    if (use_fp16 && net.hidden_size == 64u && net.can_fused_mlp_rollout() && flash_symlog_uniform) {
        RolloutSpec rspec;
        rspec.obs_dim_pad     = obs_dim_pad;
        rspec.num_layers      = net.num_layers;
        rspec.actor_out_dim   = O;
        rspec.loop_depth      = net.loop_depth;
        rspec.use_obs_rms     = use_rms;
        rspec.boot_only       = false;
        rspec.use_action_mask = has_mask;
        rspec.use_symlog      = net.use_symlog;
        rspec.skip_value      = has_cobs;
        rspec.disc_1br_8      = (act_spec.action_type == ACT_DISCRETE && act_spec.action_branches == 1u && O <= 8u);
        rspec.use_w_trans     = (net.w_enc_t_f16_off != 0u) && (net.num_layers == 1u) && (std::getenv("MP_ROLL_GENERIC") == nullptr);
        rspec.pin_wblk        = (std::getenv("MP_ROLL_PIN_WBLK") != nullptr);
        id<MTLComputePipelineState> pso_roll = rollout_mlp_h64_specialized(ctx, rspec);
        id<MTLComputePipelineState> pso_dual = (self_play && !net.is_looped_mlp()) ? rollout_mlp_dual_h64_specialized(ctx, rspec) : nil;
        rspec.boot_only       = true;
        id<MTLComputePipelineState> pso_boot = rollout_mlp_h64_specialized(ctx, rspec);
        for (uint32_t p = 0; p < num_pols; ++p) {
            nets[p].pso_mlp_fused_h64_spec = pso_roll;
            nets[p].pso_mlp_fused_h64_boot = pso_boot;
            nets[p].pso_mlp_dual_h64_spec  = pso_dual;
        }
        if (self_play) {
            for (uint32_t k = 0; k < (sp_pipelined ? 2u : 1u); ++k) {
                opp_nets[k].pso_mlp_fused_h64_spec = pso_roll;
                opp_nets[k].pso_mlp_fused_h64_boot = pso_boot;
            }
        }
    }
    const uint32_t flash_threads = net.flash_ppo_threads();
    // FlashPPO-128 is gradient-exact but compute-bound at H=128 (measured: ties/loses vs unfused SGM),
    // so it is opt-in via MP_FLASH128=1. H=64 FlashPPO (memory-bound regime) is always on.
    const bool     flash_h_ok    = (net.hidden_size != 128u) || (std::getenv("MP_FLASH128") != nullptr);
    const bool     flash_tg_ok   = flash_h_ok && (pso_flash_ppo.maxTotalThreadsPerThreadgroup >= flash_threads) &&
                                   (std::getenv("MP_DISABLE_FLASH") == nullptr) && flash_ppo_allowed(cfg);
    const uint32_t flash_max_slices = std::getenv("MP_FLASH_SLICES") ? static_cast<uint32_t>(std::atoi(std::getenv("MP_FLASH_SLICES")))
                                                                     : ((net.hidden_size == 128u) ? 10u : 40u);
    if (!flash_ppo_allowed(cfg) && flash_h_ok && net.can_flash_ppo() && !cfg.quiet) {
        std::printf("[metalpuffer] NOTE: an option that changes the loss or the optimizer is set -> using unfused PPO path "
                    "(FlashPPO has its own)\n");
    } else if (!flash_tg_ok && flash_h_ok && net.can_flash_ppo() && !cfg.quiet && std::getenv("MP_DISABLE_FLASH") == nullptr) {
        std::printf("[metalpuffer] NOTE: %s limited to %lu threads/TG (need %u) -> using unfused PPO path\n",
                    net.flash_ppo_kernel(), static_cast<unsigned long>(pso_flash_ppo.maxTotalThreadsPerThreadgroup), flash_threads);
    }
    std::unique_ptr<CpuPpoShare>    cpu_share;
    std::unique_ptr<CpuMinGruShare> cpu_mingru_share;
    if (cpu_share_wanted && flash_tg_ok) {
        const char*    thr_env = std::getenv("MP_CPU_THREADS");
        const uint32_t threads = thr_env ? static_cast<uint32_t>(std::max(1, std::atoi(thr_env)))
                                         : std::max(2u, std::thread::hardware_concurrency()) - 1u;
        cpu_share = std::make_unique<CpuPpoShare>(ctx.device, net.padded_param_count() + 8u, threads - 1u, cpu_share_cfg);
        if (!cfg.quiet) {
            std::printf("[metalpuffer] CPU share: %u CPU threads train part of each FlashPPO minibatch (%s%s%s)\n", threads,
                        cpu_share_cfg < 0.0f ? "auto-balanced" : "fixed fraction",
                        cpu_lag_cfg ? "; the first minibatch's part one iteration late" : "",
                        (cpu_lag_cfg && cfg.vtrace_lag) ? " + V-Trace" : "");
        }
    } else if (cpu_mingru_wanted) {
        const char*    thr_env = std::getenv("MP_CPU_THREADS");
        const uint32_t hw      = std::max(2u, std::thread::hardware_concurrency());
        const uint32_t def_thr = (hw > 6u) ? std::min(6u, hw - 3u) : (hw - 1u);
        const uint32_t threads = thr_env ? static_cast<uint32_t>(std::max(1, std::atoi(thr_env))) : def_thr;
        cpu_mingru_share = std::make_unique<CpuMinGruShare>(ctx.device, net.padded_param_count() + 8u, threads - 1u,
                                                            cpu_share_cfg);
        if (!cfg.quiet) {
            std::printf("[metalpuffer] CPU+SME2 share: %u CPU threads co-train part of each MinGRU minibatch (%s, %s%s)\n",
                        threads, cpu_share_cfg < 0.0f ? "auto-balanced" : "fixed fraction",
                        mg_lag_cfg ? "1-lag + 0-lag UMA" : "0-lag UMA",
                        (mg_lag_cfg && cfg.vtrace_lag) ? " + V-Trace" : "");
        }
    }
    id<MTLComputePipelineState> pso_flash_red      = ctx.pso("flash_ppo_reduce");
    id<MTLComputePipelineState> pso_flash_red_norm = ctx.pso("flash_ppo_reduce_and_norm");
    id<MTLComputePipelineState> pso_cpu_grad_add      = ctx.pso("cpu_mingru_grad_add");
    id<MTLComputePipelineState> pso_cpu_grad_add_norm = ctx.pso("cpu_mingru_grad_add_and_norm");
    id<MTLComputePipelineState> pso_ppo_p1      = ctx.pso(use_fp16 ? "ppo_loss_grad_p1_f16" : "ppo_loss_grad_p1");
    id<MTLComputePipelineState> pso_ppo_fin     = ctx.pso("ppo_loss_metrics_finalize");
    id<MTLComputePipelineState> pso_norm_p1     = ctx.pso("grad_norm_sq_p1");
    id<MTLComputePipelineState> pso_adamw       = ctx.pso(cfg.use_bf16 ? "adamw_fused_clip_step_bf16"
                                                                       : (use_fp16 ? "adamw_fused_clip_step_f16"
                                                                                   : "adamw_fused_clip_step"));
    id<MTLComputePipelineState> pso_adamw_trans = ctx.pso("adamw_fused_clip_step_f16_trans");
    const bool need_w_trans_sync = !cfg.use_bf16 && (net.w_enc_t_f16_off != 0u);
    auto encode_adamw_fp16_step = [&](id<MTLComputeCommandEncoder> enc, const PufferNet& pnet,
                                      const AdamWParams& ap, const Tensor& met_t, size_t metrics_off) {
        [enc setBuffer:pnet.weights_arena.buf     offset:0 atIndex:0];
        [enc setBuffer:pnet.weights_f16_arena.buf offset:0 atIndex:1];
        [enc setBuffer:pnet.grads_arena.buf       offset:0 atIndex:2];
        [enc setBuffer:pnet.opt_m_arena.buf       offset:0 atIndex:3];
        [enc setBuffer:pnet.opt_v_arena.buf       offset:0 atIndex:4];
        [enc setBuffer:norm_partials.buf          offset:norm_partials.offset_bytes atIndex:5];
        [enc setBuffer:met_t.buf                  offset:metrics_off atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        if (need_w_trans_sync && pnet.w_enc_t_f16_off != 0u && pso_adamw_trans != nil) {
            const FlashTransParams tp{
                ap.total_params,
                static_cast<uint32_t>(pnet.W_enc.offset_bytes >> 2u),
                pnet.enc_in_pad,
                static_cast<uint32_t>(pnet.layers[0].W_blk.offset_bytes >> 2u),
                pnet.w_enc_t_f16_off,
                pnet.w_blk_t_f16_off
            };
            [enc setBytes:&tp length:sizeof(tp) atIndex:8];
            dispatch_1d(enc, pso_adamw_trans, ap.total_params, 256u);
        } else {
            dispatch_1d(enc, pso_adamw, ap.total_params, 256u);
        }
    };

    // Opt-in per-kernel GPU timing (MP_PROFILE_KERNELS=1): each profiled kernel gets its own timed encoder.
    // Off by default; then prof_switch() is a no-op and every encoder is created exactly as before.
    KernelProfiler kprof;
    if (std::getenv("MP_PROFILE_KERNELS") != nullptr) {
        // Per minibatch: up to 8 encoders in ppo.mm's update paths, and 5 per layer plus 10 in the fp16 network passes.
        const uint32_t per_mb  = 5u * net.num_layers + 18u;
        const uint32_t enc_cap = T * (num_pols + 2u) + num_pols * (per_mb * cfg.update_epochs * cfg.num_minibatches + 4u) + 16u;
        if (cfg.async_mode) {
            std::fprintf(stderr, "[metalpuffer] WARNING: MP_PROFILE_KERNELS does not cover --async; ignored\n");
        } else if (!kprof.init(ctx.device, enc_cap)) {
            std::fprintf(stderr, "[metalpuffer] WARNING: MP_PROFILE_KERNELS: no timestamp sampling at encoder boundaries; ignored\n");
        }
    }
    const bool prof_on = kprof.enabled();
    bool reported_flash_dispatch = false;
    // The networks time their own fp16 rollout body and training passes with the same profiler.
    if (prof_on) for (uint32_t p = 0; p < num_pols; ++p) nets[p].kprof = &kprof;
    auto prof_switch = [&](__strong id<MTLComputeCommandEncoder>& enc, id<MTLCommandBuffer> cmd, const char* label) {
        if (!prof_on) return;
        if (enc) [enc endEncoding];
        enc = kprof.encoder(cmd, label);
    };

    JitMegaKind jit_mega_kind = JitMegaKind::None;
    id<MTLComputePipelineState> pso_jit_megakernel = nil;
    if (cfg.fused_env_rollout && cfg.backend == BackendType::GPU && use_fp16 && !cfg.use_bf16 && !prof_on &&
        !has_frontend && !has_cobs && !multi_pol && act_spec.action_type == ACT_DISCRETE &&
        act_spec.action_branches == 1u && O >= 1u && O <= 8u && std::getenv("MP_NO_MEGAKERNEL") == nullptr) {
        if (net.is_mlp() && H == 64u && L >= 1u && L <= 4u && (!net.is_looped_mlp() || L == 1u)) {
            if (!self_play && K_agents == 1u && obs_dim_pad <= 128u) {
                jit_mega_kind = JitMegaKind::MlpSingleH64;
            } else if (self_play && K_agents == 2u && !net.is_looped_mlp() && obs_dim_pad <= 40u) {
                jit_mega_kind = JitMegaKind::MlpSelfPlayH64;
            }
        } else if (!net.is_mlp() && !self_play && K_agents == 1u &&
                   H == 32u && L >= 1u && L <= 4u && obs_dim_pad <= 128u) {
            jit_mega_kind = JitMegaKind::MinGruSingleH32;
        }
        if (jit_mega_kind != JitMegaKind::None) {
            pso_jit_megakernel = compile_jit_rollout_megakernel(
                ctx, jit_mega_kind, espec.type, lenv.gpu_plugin.jit_full_src,
                obs_dim_pad, L, O, T, has_mask, net.use_symlog, net.hl_gauss, net.rms_norm, net.loop_depth
            );
            if (!pso_jit_megakernel) jit_mega_kind = JitMegaKind::None;
        }
    }
    // Rollout path autotune (--m4-maxout): the JIT megakernel and the single-encoder rollout compute the same rollout,
    // but which is faster depends on the env (the megakernel runs env_step on 64 of each threadgroup's 256 threads).
    // Iterations 1..6 alternate the two paths, their GPU rollout times are compared and the faster path is kept from
    // iteration 8 on. MP_ROLLOUT_PATH=mega|single pins a path instead.
    bool mega_on   = (pso_jit_megakernel != nil);
    bool mega_tune = mega_on;
    if (const char* rp = std::getenv("MP_ROLLOUT_PATH")) {
        mega_tune = false;
        if (std::strcmp(rp, "single") == 0) mega_on = false;
    }
    double   mega_tune_ms[2] = {0.0, 0.0};
    uint32_t mega_tune_n[2]  = {0u, 0u};

    // Pre-allocated MTLSharedEvents for single-cmdbuf CPU ping-pong (zero hot-loop allocs!)
    id<MTLSharedEvent> cpu_ev_gpu = (cfg.backend == BackendType::CPU) ? [ctx.device newSharedEvent] : nil;
    id<MTLSharedEvent> cpu_ev_cpu = (cfg.backend == BackendType::CPU) ? [ctx.device newSharedEvent] : nil;
    uint64_t ev_gpu_seq = 0ULL;
    uint64_t ev_cpu_seq = 0ULL;
    // CPU games: each half step of the rollout is a command buffer of its own, committed once the games it depends on have
    // stepped. The GPU can finish its work without waiting on an event from the CPU.
    // MP_ROLLOUT_ONE_BUFFER=1 goes back to the single buffer, unless MP_SLOW_ENV says that a step may take seconds.
    const bool half_buffers = !self_play && !multi_pol &&
                              (std::getenv("MP_SLOW_ENV") != nullptr || std::getenv("MP_ROLLOUT_ONE_BUFFER") == nullptr);

    // 3. Startup initialization (diversify env & RNG seeds per distributed rank!)
    const uint64_t rank_seed = cfg.seed + ((!cfg.dist_master.empty() && cfg.dist_world > 1u)
        ? (static_cast<uint64_t>(cfg.dist_rank) * 1000003ULL) : 0ULL);
    {
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            gpu_rollout_arena.clear_gpu(cmd);
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            SampleParams sp{};
            sp.B = B; sp.H = H; sp.actor_out_dim = O;
            sp.step_seed_lo = static_cast<uint32_t>(rank_seed & 0xFFFFFFFFu);
            sp.step_seed_hi = static_cast<uint32_t>(rank_seed >> 32);
            [enc setBuffer:policy_rngs.buf offset:policy_rngs.offset_bytes atIndex:0];
            [enc setBytes:&sp length:sizeof(sp) atIndex:1];
            dispatch_1d(enc, pso_rng_init, B);

            if (cfg.backend == BackendType::GPU) {
                EnvKernelParams ep{B, obs_dim, obs_dim_pad,
                                   static_cast<uint32_t>(rank_seed & 0xFFFFFFFFu),
                                   static_cast<uint32_t>(rank_seed >> 32),
                                   act_stride, O, cur_difficulty, c_obs_dim, c_obs_pad, 0u, 0u};
                [enc setBuffer:env_states.buf          offset:env_states.offset_bytes          atIndex:0];
                [enc setBuffer:slots[0].obs.buf        offset:slots[0].obs.offset_bytes        atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                [enc setBuffer:slots[0].masks.buf      offset:slots[0].masks.offset_bytes      atIndex:3];
                [enc setBuffer:slots[0].critic_obs.buf offset:slots[0].critic_obs.offset_bytes atIndex:4];
                uint32_t init_threads = (espec.type == EnvType::PluginGpu && K_agents > 1u) ? (B / K_agents) : B;
                dispatch_1d(enc, lenv.pso_env_init, init_threads);

                // Initialize GPU-private slots[0].dones[0..B-1] = 1.0f
                float one_f = 1.0f;
                [enc setBuffer:slots[0].dones.buf offset:slots[0].dones.offset_bytes atIndex:0];
                [enc setBytes:&B     length:sizeof(B)     atIndex:1];
                [enc setBytes:&one_f length:sizeof(one_f) atIndex:2];
                dispatch_1d(enc, pso_fill_f32, B);

                if (use_rms) {
                    for (uint32_t p = 0; p < num_pols; ++p) {
                        if (nets[p].rms_count.host_ptr[0] < 1.0f) {
                            size_t poff = static_cast<size_t>(p) * B_slice * slot_obs_cols * slot_obs_elem;
                            nets[p].encode_obs_rms_update(enc, slots[0].obs.buf, slots[0].obs.offset_bytes + poff,
                                                          multi_pol ? B_slice : B, gpu_obs_f16);
                        }
                        if (has_cobs && nets[p].c_rms_count.host_ptr[0] < 1.0f) {
                            size_t cpoff = static_cast<size_t>(p) * B_slice * slot_cobs_cols * slot_obs_elem;
                            nets[p].encode_c_obs_rms_update(enc, slots[0].critic_obs.buf, slots[0].critic_obs.offset_bytes + cpoff,
                                                            multi_pol ? B_slice : B, gpu_obs_f16);
                        }
                    }
                }
            }
            [enc endEncoding];
            if (self_play && sp_pool.gpu_pool) {
                id<MTLBlitCommandEncoder> sblit = [cmd blitCommandEncoder];
                sp_pool.encode_gpu_copy(sblit, net, sp_pool.slot_phys[0], obs_dim);
                [sblit endEncoding];
                sp_pool.commit_gpu_slot0(net.has_obs_rms);
            }
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        if (cfg.backend == BackendType::CPU) {
            init_cpu_envs(lenv, env_states.raw_ptr, slots[0].obs.host_ptr,
                          has_cobs ? slots[0].critic_obs.host_ptr : nullptr,
                          has_mask ? slots[0].masks.u8_ptr() : nullptr,
                          B, rank_seed, cur_difficulty);
            for (uint32_t b = 0; b < B; ++b) slots[0].dones.host_ptr[b] = 1.0f;
            if (use_rms) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    for (uint32_t p = 0; p < num_pols; ++p) {
                        if (nets[p].rms_count.host_ptr[0] < 1.0f) {
                            size_t poff = static_cast<size_t>(p) * B_slice * slot_obs_cols * slot_obs_elem;
                            nets[p].encode_obs_rms_update(enc, slots[0].obs.buf, slots[0].obs.offset_bytes + poff,
                                                          multi_pol ? B_slice : B, false);
                        }
                        if (has_cobs && nets[p].c_rms_count.host_ptr[0] < 1.0f) {
                            size_t cpoff = static_cast<size_t>(p) * B_slice * slot_cobs_cols * slot_obs_elem;
                            nets[p].encode_c_obs_rms_update(enc, slots[0].critic_obs.buf, slots[0].critic_obs.offset_bytes + cpoff,
                                                            multi_pol ? B_slice : B, false);
                        }
                    }
                    [enc endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                }
            }
        }
        if (self_play && !sp_pool.gpu_pool) sp_pool.snapshot(net, 0u);
    }

    Pcg32 host_rng;
    pcg32_seed(&host_rng, cfg.seed ^ 0x9E3779B97F4A7C15ULL, 777ULL);

    auto fill_permutations = [&](uint32_t buf_idx) {
        uint32_t* perm_ptr = perm_tensor[buf_idx].u32_ptr();
        for (uint32_t pol = 0; pol < num_pols; ++pol) {
            const uint32_t base_env = pol * B_slice;
            for (uint32_t e = 0; e < cfg.update_epochs; ++e) {
                uint32_t* p = perm_ptr + (static_cast<size_t>(pol) * cfg.update_epochs + e) * B_train;
                for (uint32_t i = 0; i < B_train; ++i) p[i] = base_env + i;
                for (uint32_t i = B_train - 1u; i > 0u; --i) {
                    uint32_t j = pcg32_bounded(&host_rng, i + 1u);
                    std::swap(p[i], p[j]);
                }
            }
        }
    };

    struct ObsView {
        id<MTLBuffer> buf;
        size_t        off;
        uint32_t      row_stride;
        MPSMatrix*    mat;
    };
    auto prep_gpu_obs = [&](id<MTLCommandBuffer> cmd, const PufferNet& pnet, RolloutSlot& sl, uint32_t t, int slice_idx) -> ObsView {
        const uint32_t rows = (slice_idx >= 0) ? rollout_batch : B;
        const size_t src_off = sl.obs.offset_bytes + t * step_obs_bytes + ((slice_idx > 0) ? (static_cast<size_t>(slice_idx) * slice_obs_bytes) : 0u);
        const bool direct = !pnet.has_obs_rms && (gpu_obs_f16 || obs_dim == obs_dim_pad);
        if (direct) {
            MPSMatrix* m = (!has_frontend)
                ? ((slice_idx >= 0) ? sl.obs_mats_slice[slice_idx][t] : sl.obs_mats_full[t])
                : nil;
            return {sl.obs.buf, src_off, slot_obs_cols, m};
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bp{rows, obs_dim, obs_dim_pad, pnet.has_obs_rms ? 1.0f : 0.0f};
        [enc setBuffer:sl.obs.buf           offset:src_off                      atIndex:0];
        [enc setBuffer:pnet.r_obs_work.buf  offset:pnet.r_obs_work.offset_bytes atIndex:1];
        [enc setBuffer:pnet.rms_mean.buf    offset:pnet.rms_mean.offset_bytes   atIndex:2];
        [enc setBuffer:pnet.rms_inv_std.buf offset:pnet.rms_inv_std.offset_bytes atIndex:3];
        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
        dispatch_2d(enc, gpu_obs_f16 ? pnet.pso_norm_obs_f16 : pnet.pso_norm_obs_f32, obs_dim_pad, rows, 32u, 8u);
        [enc endEncoding];
        return {pnet.r_obs_work.buf, pnet.r_obs_work.offset_bytes, obs_dim_pad, pnet.m_r_obs_work};
    };

    auto prep_cpu_obs = [&](id<MTLCommandBuffer> cmd, const PufferNet& pnet, RolloutSlot& sl, uint32_t t, uint32_t slice_idx) -> ObsView {
        const size_t src_off = sl.obs.offset_bytes + t * step_obs_bytes + static_cast<size_t>(slice_idx) * slice_obs_bytes;
        const bool direct = !use_fp16 && !pnet.has_obs_rms && (obs_dim == obs_dim_pad);
        if (direct) {
            return {sl.obs.buf, src_off, obs_dim, has_frontend ? nil : sl.obs_mats_slice[slice_idx][t]};
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bp{rollout_batch, obs_dim, obs_dim_pad, pnet.has_obs_rms ? 1.0f : 0.0f};
        [enc setBuffer:sl.obs.buf           offset:src_off                      atIndex:0];
        [enc setBuffer:pnet.r_obs_work.buf  offset:pnet.r_obs_work.offset_bytes atIndex:1];
        [enc setBuffer:pnet.rms_mean.buf    offset:pnet.rms_mean.offset_bytes   atIndex:2];
        [enc setBuffer:pnet.rms_inv_std.buf offset:pnet.rms_inv_std.offset_bytes atIndex:3];
        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
        dispatch_2d(enc, use_fp16 ? pnet.pso_cast_obs : pnet.pso_norm_obs_f32, obs_dim_pad, rollout_batch, 32u, 8u);
        [enc endEncoding];
        return {pnet.r_obs_work.buf, pnet.r_obs_work.offset_bytes, obs_dim_pad, pnet.m_r_obs_work};
    };

    auto eval_rollout_ctde_critic = [&](id<MTLCommandBuffer> cmd, const PufferNet& pnet, RolloutSlot& sl,
                                        uint32_t t, int slice_idx, id<MTLBuffer> out_v_buf, size_t out_v_off) {
        if (!pnet.has_critic_obs()) return;
        const uint32_t rows = (slice_idx >= 0) ? rollout_batch : B;
        const size_t src_off = sl.critic_obs.offset_bytes + t * step_cobs_bytes +
                               ((slice_idx > 0) ? (static_cast<size_t>(slice_idx) * slice_cobs_bytes) : 0u);
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            BiasActParams bp{rows, c_obs_dim, c_obs_pad, pnet.has_obs_rms ? 1.0f : 0.0f};
            [enc setBuffer:sl.critic_obs.buf      offset:src_off                         atIndex:0];
            [enc setBuffer:pnet.r_c_obs_work.buf  offset:pnet.r_c_obs_work.offset_bytes  atIndex:1];
            [enc setBuffer:pnet.c_rms_mean.buf    offset:pnet.c_rms_mean.offset_bytes    atIndex:2];
            [enc setBuffer:pnet.c_rms_inv_std.buf offset:pnet.c_rms_inv_std.offset_bytes atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            id<MTLComputePipelineState> pso_n = (cfg.backend == BackendType::GPU)
                ? (gpu_obs_f16 ? pnet.pso_norm_obs_f16 : pnet.pso_norm_obs_f32)
                : (use_fp16 ? pnet.pso_cast_obs : pnet.pso_norm_obs_f32);
            dispatch_2d(enc, pso_n, c_obs_pad, rows, 32u, 8u);
            [enc endEncoding];
        }
        pnet.encode_rollout_critic_ctde(cmd, pnet.m_r_c_obs_work, out_v_buf, out_v_off);
    };

    const size_t h_layer_stride = static_cast<size_t>(B) * H * h_elem_bytes;
    const size_t slice_h_bytes  = static_cast<size_t>(rollout_batch) * H * h_elem_bytes;
    const uint32_t gpu_step_threads = (espec.type == EnvType::PluginGpu && K_agents > 1u) ? (B / K_agents) : B;

    const bool zero_copy_boundary = zc_slots_wanted && !prof_on;

    auto encode_gpu_rollout = [&](id<MTLCommandBuffer> cmd, uint32_t slot_idx, uint32_t prev_slot_idx,
                                  uint32_t next_slot_idx, bool copy_from_prev) {
        RolloutSlot& sl      = slots[slot_idx];
        RolloutSlot& prev_sl = slots[prev_slot_idx];
        RolloutSlot& next_sl = slots[next_slot_idx];
        const bool   zc_bound = zero_copy_boundary;
        const EnvKernelParams ep{B, obs_dim, obs_dim_pad, 0u, 0u, act_stride, O, cur_difficulty, c_obs_dim, c_obs_pad, 0u, 0u};

        // RUNTIME JIT-FUSED T-STEP ROLLOUT MEGAKERNEL:
        // Collapses copy_from_prev + h0_saved + ALL T steps (Policy + Sampler + Inlined EnvStep) + Bootstrap into ONE
        // persistent compute dispatch (66 -> 1 dispatch on Breakout T=32, 49 -> 1 on Duel Arena T=16 self-play).
        if (pso_jit_megakernel != nil && mega_on) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (self_play && !opp_cur->has_external_weights()) {
                opp_cur->encode_sync_weights_to_fp16(enc);
            }
            RolloutSlot& bnd_sl = zc_bound ? next_sl : prev_sl;
            encode_jit_megakernel_rollout(
                enc, pso_jit_megakernel, jit_mega_kind,
                net, self_play ? opp_cur : nullptr,
                env_states,
                sl.obs, bnd_sl.obs, zc_bound ? 0u : (static_cast<size_t>(T) * step_obs_bytes),
                sl.actions, sl.logprobs, sl.values, sl.rewards,
                sl.dones, bnd_sl.dones, zc_bound ? 0u : (static_cast<size_t>(T) * B * sizeof(float)),
                sl.masks, bnd_sl.masks, zc_bound ? 0u : (static_cast<size_t>(T) * step_mask_bytes),
                sl.last_value, policy_rngs, stats_tensor,
                h_state, sl.h0_saved, h_layer_stride,
                ep, B, T, copy_from_prev && !zc_bound, !cfg.gae_recompute, has_mask, false, zc_bound
            );
            [enc endEncoding];
            return;
        }

        // ULTRA-FAST SINGLE-ENCODER MLP GPU ROLLOUT:
        // Encodes copy_from_prev + ALL T steps (ObsNorm -> Enc+L*MLP via sgm_64x64_bias_silu_f16 -> Heads+Sample -> EnvStep)
        // + Bootstrap inside ONE SINGLE MTLComputeCommandEncoder (ZERO MPS encoder switches!)
        if (use_fp16 && net.is_mlp() && !has_frontend && !has_cobs) {
            // When every policy slice runs the fused kernel, the slices of a timestep (learner and frozen opponent in
            // self-play) are dispatched concurrently, with buffer barriers wherever one dispatch reads another's output.
            bool all_fused = net.can_fused_mlp_rollout() && (!self_play || opp_cur->can_fused_mlp_rollout());
            for (uint32_t p = 1; p < num_pols; ++p) all_fused = all_fused && nets[p].can_fused_mlp_rollout();
            const uint32_t nslices  = self_play ? 2u : (multi_pol ? num_pols : 1u);
            const bool     dual_sp  = !prof_on && self_play && all_fused &&
                                      !net.is_looped_mlp() && !opp_cur->is_looped_mlp() &&
                                      (net.hidden_size == 64u) && (opp_cur->hidden_size == 64u) &&
                                      (net.use_symlog == opp_cur->use_symlog);
            const bool     concurrent = !prof_on && all_fused && (nslices > 1u) && !dual_sp;
            id<MTLComputeCommandEncoder> enc = prof_on ? nil
                : (concurrent ? [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                              : [cmd computeCommandEncoder]);
            auto barrier = [&]() { if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
            if (self_play && !opp_cur->has_external_weights()) {
                prof_switch(enc, cmd, "opp_sync");
                opp_cur->encode_sync_weights_to_fp16(enc);
            }
            if (copy_from_prev && !zc_bound) {
                prof_switch(enc, cmd, "rollout_copy");
                uint32_t obs_cnt = B * slot_obs_cols;
                [enc setBuffer:prev_sl.obs.buf offset:prev_sl.obs.offset_bytes + T * step_obs_bytes atIndex:0];
                [enc setBuffer:sl.obs.buf      offset:sl.obs.offset_bytes                           atIndex:1];
                [enc setBytes:&obs_cnt length:sizeof(obs_cnt) atIndex:2];
                dispatch_1d(enc, pso_copy_f16, obs_cnt);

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

            for (uint32_t t = 0; t < T; ++t) {
                barrier();  // obs(t): from the copies above (t = 0) or the previous env step
                const size_t tb_f32_off      = static_cast<size_t>(t) * B * sizeof(float);
                const size_t tb_act_off      = static_cast<size_t>(t) * B * act_stride * sizeof(uint32_t);
                const size_t tb_mask_off     = static_cast<size_t>(t) * step_mask_bytes;
                const size_t next_tb_f32_off = static_cast<size_t>(t + 1u) * B * sizeof(float);

                if (dual_sp) {
                    net.encode_rollout_mlp_dual_sample(
                        enc, *opp_cur,
                        sl.obs.buf,      sl.obs.offset_bytes      + t * step_obs_bytes,
                        policy_rngs.buf, policy_rngs.offset_bytes,
                        sl.actions.buf,  sl.actions.offset_bytes  + tb_act_off,
                        sl.logprobs.buf, sl.logprobs.offset_bytes + tb_f32_off,
                        sl.values.buf,   sl.values.offset_bytes   + tb_f32_off,
                        sl.masks.buf,    sl.masks.offset_bytes    + tb_mask_off,
                        has_mask
                    );
                } else for (uint32_t sl_i = 0; sl_i < nslices; ++sl_i) {
                    const PufferNet& pnet = (self_play && sl_i == 1u) ? *opp_cur : nets[sl_i];
                    const uint32_t rows = (nslices > 1u) ? rollout_batch : B;
                    const size_t elem_off = static_cast<size_t>(sl_i) * rollout_batch;
                    const size_t raw_off  = sl.obs.offset_bytes + t * step_obs_bytes + ((nslices > 1u) ? (static_cast<size_t>(sl_i) * slice_obs_bytes) : 0u);
                    prof_switch(enc, cmd, (self_play && sl_i == 1u) ? "rollout_opp" : "rollout_net");
                    if (pnet.can_fused_mlp_rollout()) {
                        pnet.encode_rollout_mlp_fused_sample(
                            enc, sl.obs.buf, raw_off,
                            policy_rngs.buf, policy_rngs.offset_bytes + elem_off * sizeof(Pcg32),
                            sl.actions.buf,  sl.actions.offset_bytes  + tb_act_off + elem_off * act_stride * sizeof(uint32_t),
                            sl.logprobs.buf, sl.logprobs.offset_bytes + tb_f32_off + elem_off * sizeof(float),
                            sl.values.buf,   sl.values.offset_bytes   + tb_f32_off + elem_off * sizeof(float),
                            sl.masks.buf,    sl.masks.offset_bytes    + tb_mask_off + elem_off * mask_cols,
                            pnet.has_obs_rms, has_mask, false
                        );
                    } else {
                        id<MTLBuffer> obuf = sl.obs.buf;
                        size_t        ooff = raw_off;
                        if (pnet.has_obs_rms) {
                            BiasActParams bp{rows, obs_dim, obs_dim_pad, 1.0f};
                            [enc setBuffer:sl.obs.buf           offset:raw_off                      atIndex:0];
                            [enc setBuffer:pnet.r_obs_work.buf  offset:pnet.r_obs_work.offset_bytes atIndex:1];
                            [enc setBuffer:pnet.rms_mean.buf    offset:pnet.rms_mean.offset_bytes   atIndex:2];
                            [enc setBuffer:pnet.rms_inv_std.buf offset:pnet.rms_inv_std.offset_bytes atIndex:3];
                            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                            dispatch_2d(enc, pnet.pso_norm_obs_f16, obs_dim_pad, rows, 32u, 8u);
                            obuf = pnet.r_obs_work.buf;
                            ooff = pnet.r_obs_work.offset_bytes;
                        }
                        const Tensor* xf = pnet.encode_rollout_mlp_in_enc(enc, obuf, ooff);
                        pnet.encode_rollout_heads_sample(
                            enc, xf,
                            policy_rngs.buf, policy_rngs.offset_bytes + elem_off * sizeof(Pcg32),
                            sl.actions.buf,  sl.actions.offset_bytes  + tb_act_off + elem_off * act_stride * sizeof(uint32_t),
                            sl.logprobs.buf, sl.logprobs.offset_bytes + tb_f32_off + elem_off * sizeof(float),
                            sl.values.buf,   sl.values.offset_bytes   + tb_f32_off + elem_off * sizeof(float),
                            sl.masks.buf,    sl.masks.offset_bytes    + tb_mask_off + elem_off * mask_cols,
                            has_mask, false
                        );
                    }
                }
                barrier();  // actions(t) from every policy slice
                prof_switch(enc, cmd, "env_step");
                const bool bnd = zc_bound && (t + 1u == T);
                RolloutSlot& dsl = bnd ? next_sl : sl;
                const size_t d_ooff = bnd ? dsl.obs.offset_bytes        : (sl.obs.offset_bytes        + (t + 1u) * step_obs_bytes);
                const size_t d_moff = bnd ? dsl.masks.offset_bytes      : (sl.masks.offset_bytes      + (t + 1u) * step_mask_bytes);
                const size_t d_coff = bnd ? dsl.critic_obs.offset_bytes : (sl.critic_obs.offset_bytes + (t + 1u) * step_cobs_bytes);
                [enc setBuffer:env_states.buf   offset:env_states.offset_bytes                  atIndex:0];
                [enc setBuffer:sl.actions.buf   offset:sl.actions.offset_bytes + tb_act_off     atIndex:1];
                [enc setBuffer:dsl.obs.buf      offset:d_ooff                                   atIndex:2];
                [enc setBuffer:sl.rewards.buf   offset:sl.rewards.offset_bytes + tb_f32_off     atIndex:3];
                [enc setBuffer:sl.dones.buf     offset:sl.dones.offset_bytes + next_tb_f32_off  atIndex:4];
                [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes                atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc setBuffer:dsl.masks.buf      offset:d_moff                                 atIndex:7];
                [enc setBuffer:dsl.critic_obs.buf offset:d_coff                                 atIndex:8];
                dispatch_1d(enc, lenv.pso_env_step, gpu_step_threads);
            }

            // Bootstrap at t = T in the SAME encoder!
            barrier();  // obs(T) / dones(T) from the last env step
            if (zc_bound) {
                uint32_t dn_cnt = B;
                [enc setBuffer:sl.dones.buf      offset:sl.dones.offset_bytes + static_cast<size_t>(T) * B * sizeof(float) atIndex:0];
                [enc setBuffer:next_sl.dones.buf offset:next_sl.dones.offset_bytes                                         atIndex:1];
                [enc setBytes:&dn_cnt length:sizeof(dn_cnt) atIndex:2];
                dispatch_1d(enc, pso_copy_f32, dn_cnt);
            }
            prof_switch(enc, cmd, "rollout_boot");
            RolloutSlot& boot_sl = zc_bound ? next_sl : sl;
            const size_t boot_base_off = boot_sl.obs.offset_bytes + (zc_bound ? 0u : (T * step_obs_bytes));
            for (uint32_t pol = 0; pol < num_pols; ++pol) {
                const PufferNet& pnet = nets[pol];
                const uint32_t rows = (nslices > 1u) ? rollout_batch : B;
                const size_t elem_off = static_cast<size_t>(pol) * rollout_batch;
                const size_t raw_off  = boot_base_off + ((nslices > 1u) ? (static_cast<size_t>(pol) * slice_obs_bytes) : 0u);
                if (pnet.can_fused_mlp_rollout()) {
                    pnet.encode_rollout_mlp_fused_boot(
                        enc, boot_sl.obs.buf, raw_off,
                        sl.last_value.buf, sl.last_value.offset_bytes + elem_off * sizeof(float),
                        pnet.has_obs_rms
                    );
                } else {
                    id<MTLBuffer> obuf = boot_sl.obs.buf;
                    size_t        ooff = raw_off;
                    if (pnet.has_obs_rms) {
                        BiasActParams bp{rows, obs_dim, obs_dim_pad, 1.0f};
                        [enc setBuffer:boot_sl.obs.buf      offset:raw_off                      atIndex:0];
                        [enc setBuffer:pnet.r_obs_work.buf  offset:pnet.r_obs_work.offset_bytes atIndex:1];
                        [enc setBuffer:pnet.rms_mean.buf    offset:pnet.rms_mean.offset_bytes   atIndex:2];
                        [enc setBuffer:pnet.rms_inv_std.buf offset:pnet.rms_inv_std.offset_bytes atIndex:3];
                        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                        dispatch_2d(enc, pnet.pso_norm_obs_f16, obs_dim_pad, rows, 32u, 8u);
                        obuf = pnet.r_obs_work.buf;
                        ooff = pnet.r_obs_work.offset_bytes;
                    }
                    const Tensor* x_boot = pnet.encode_rollout_mlp_in_enc(enc, obuf, ooff);
                    pnet.encode_rollout_critic_boot(enc, x_boot, sl.last_value.buf,
                                                    sl.last_value.offset_bytes + elem_off * sizeof(float));
                }
            }
            [enc endEncoding];
            return;
        }

        // ULTRA-FAST SINGLE-ENCODER MINGRU FUSED GPU ROLLOUT (--fused-rollout):
        // Encodes copy_from_prev + h0_saved + ALL T steps (mingru_fused_rollout_sample_h32_f16 -> EnvStep)
        // + optional Bootstrap inside ONE SINGLE MTLComputeCommandEncoder (eliminating 66 encoder teardowns
        // and the 131,072-thread heads_sample_rollout_f16 kernel).
        bool all_mingru_fused = use_fp16 && !net.is_mlp() && !has_frontend && !has_cobs &&
                                net.fused_rollout && net.can_fuse_rollout() &&
                                (!self_play || (opp_cur->fused_rollout && opp_cur->can_fuse_rollout()));
        for (uint32_t p = 1; p < num_pols; ++p) {
            all_mingru_fused = all_mingru_fused && nets[p].fused_rollout && nets[p].can_fuse_rollout();
        }
        if (all_mingru_fused) {
            const uint32_t nslices = self_play ? 2u : (multi_pol ? num_pols : 1u);
            const bool concurrent = !prof_on && (nslices > 1u);
            id<MTLComputeCommandEncoder> enc = prof_on ? nil
                : (concurrent ? [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                              : [cmd computeCommandEncoder]);
            auto barrier = [&]() { if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
            if (self_play && !opp_cur->has_external_weights()) {
                prof_switch(enc, cmd, "opp_sync");
                opp_cur->encode_sync_weights_to_fp16(enc);
            }
            if (copy_from_prev && !zc_bound) {
                prof_switch(enc, cmd, "rollout_copy");
                uint32_t obs_cnt = B * slot_obs_cols;
                [enc setBuffer:prev_sl.obs.buf offset:prev_sl.obs.offset_bytes + T * step_obs_bytes atIndex:0];
                [enc setBuffer:sl.obs.buf      offset:sl.obs.offset_bytes                           atIndex:1];
                [enc setBytes:&obs_cnt length:sizeof(obs_cnt) atIndex:2];
                dispatch_1d(enc, pso_copy_f16, obs_cnt);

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
            {
                if (!copy_from_prev) prof_switch(enc, cmd, "rollout_copy");
                uint32_t h_cnt = L * B * H;
                [enc setBuffer:h_state.buf     offset:h_state.offset_bytes     atIndex:0];
                [enc setBuffer:sl.h0_saved.buf offset:sl.h0_saved.offset_bytes atIndex:1];
                [enc setBytes:&h_cnt length:sizeof(h_cnt) atIndex:2];
                dispatch_1d(enc, pso_copy_f16, h_cnt);
            }

            for (uint32_t t = 0; t < T; ++t) {
                barrier();
                const size_t tb_f32_off      = static_cast<size_t>(t) * B * sizeof(float);
                const size_t tb_act_off      = static_cast<size_t>(t) * B * act_stride * sizeof(uint32_t);
                const size_t tb_mask_off     = static_cast<size_t>(t) * step_mask_bytes;
                const size_t next_tb_f32_off = static_cast<size_t>(t + 1u) * B * sizeof(float);

                for (uint32_t sl_i = 0; sl_i < nslices; ++sl_i) {
                    const PufferNet& pnet = (self_play && sl_i == 1u) ? *opp_cur : nets[sl_i];
                    const size_t elem_off = static_cast<size_t>(sl_i) * rollout_batch;
                    const size_t raw_off  = sl.obs.offset_bytes + t * step_obs_bytes +
                                            ((nslices > 1u) ? (static_cast<size_t>(sl_i) * slice_obs_bytes) : 0u);
                    prof_switch(enc, cmd, (self_play && sl_i == 1u) ? "rollout_opp" : "roll_body");
                    pnet.encode_rollout_mingru_fused_sample(
                        enc,
                        sl.obs.buf,      raw_off,
                        sl.dones.buf,    sl.dones.offset_bytes + tb_f32_off + elem_off * sizeof(float),
                        h_state.buf,     h_state.offset_bytes + sl_i * slice_h_bytes, h_layer_stride,
                        h_state.buf,     h_state.offset_bytes + sl_i * slice_h_bytes,
                        policy_rngs.buf, policy_rngs.offset_bytes + elem_off * sizeof(Pcg32),
                        sl.actions.buf,  sl.actions.offset_bytes  + tb_act_off + elem_off * act_stride * sizeof(uint32_t),
                        sl.logprobs.buf, sl.logprobs.offset_bytes + tb_f32_off + elem_off * sizeof(float),
                        sl.values.buf,   sl.values.offset_bytes   + tb_f32_off + elem_off * sizeof(float),
                        sl.masks.buf,    sl.masks.offset_bytes    + tb_mask_off + elem_off * mask_cols,
                        pnet.has_obs_rms, has_mask, false
                    );
                }
                barrier();
                prof_switch(enc, cmd, "env_step");
                const bool bnd = zc_bound && (t + 1u == T);
                RolloutSlot& dsl = bnd ? next_sl : sl;
                const size_t d_ooff = bnd ? dsl.obs.offset_bytes        : (sl.obs.offset_bytes        + (t + 1u) * step_obs_bytes);
                const size_t d_moff = bnd ? dsl.masks.offset_bytes      : (sl.masks.offset_bytes      + (t + 1u) * step_mask_bytes);
                const size_t d_coff = bnd ? dsl.critic_obs.offset_bytes : (sl.critic_obs.offset_bytes + (t + 1u) * step_cobs_bytes);
                [enc setBuffer:env_states.buf   offset:env_states.offset_bytes                  atIndex:0];
                [enc setBuffer:sl.actions.buf   offset:sl.actions.offset_bytes + tb_act_off     atIndex:1];
                [enc setBuffer:dsl.obs.buf      offset:d_ooff                                   atIndex:2];
                [enc setBuffer:sl.rewards.buf   offset:sl.rewards.offset_bytes + tb_f32_off     atIndex:3];
                [enc setBuffer:sl.dones.buf     offset:sl.dones.offset_bytes + next_tb_f32_off  atIndex:4];
                [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes                atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc setBuffer:dsl.masks.buf      offset:d_moff                                 atIndex:7];
                [enc setBuffer:dsl.critic_obs.buf offset:d_coff                                 atIndex:8];
                dispatch_1d(enc, lenv.pso_env_step, gpu_step_threads);
            }

            if (zc_bound) {
                barrier();
                uint32_t dn_cnt = B;
                [enc setBuffer:sl.dones.buf      offset:sl.dones.offset_bytes + static_cast<size_t>(T) * B * sizeof(float) atIndex:0];
                [enc setBuffer:next_sl.dones.buf offset:next_sl.dones.offset_bytes                                         atIndex:1];
                [enc setBytes:&dn_cnt length:sizeof(dn_cnt) atIndex:2];
                dispatch_1d(enc, pso_copy_f32, dn_cnt);
            }
            if (!cfg.gae_recompute) {
                if (!zc_bound) barrier();
                prof_switch(enc, cmd, "rollout_boot");
                RolloutSlot& boot_sl = zc_bound ? next_sl : sl;
                const size_t boot_base_off = boot_sl.obs.offset_bytes + (zc_bound ? 0u : (T * step_obs_bytes));
                for (uint32_t pol = 0; pol < num_pols; ++pol) {
                    const PufferNet& pnet = nets[pol];
                    const size_t elem_off = static_cast<size_t>(pol) * rollout_batch;
                    const size_t raw_off  = boot_base_off +
                                            ((nslices > 1u) ? (static_cast<size_t>(pol) * slice_obs_bytes) : 0u);
                    pnet.encode_rollout_mingru_fused_boot(
                        enc,
                        boot_sl.obs.buf,   raw_off,
                        sl.dones.buf,      sl.dones.offset_bytes + (static_cast<size_t>(T) * B + elem_off) * sizeof(float),
                        h_state.buf,       h_state.offset_bytes + pol * slice_h_bytes, h_layer_stride,
                        h_boot.buf,        h_boot.offset_bytes  + pol * slice_h_bytes,
                        sl.last_value.buf, sl.last_value.offset_bytes + elem_off * sizeof(float),
                        pnet.has_obs_rms
                    );
                }
            }
            [enc endEncoding];
            return;
        }

        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (self_play && use_fp16) opp_cur->encode_sync_weights_to_fp16(enc);
            if (copy_from_prev && !zc_bound) {
                uint32_t obs_cnt = B * slot_obs_cols;
                [enc setBuffer:prev_sl.obs.buf offset:prev_sl.obs.offset_bytes + T * step_obs_bytes atIndex:0];
                [enc setBuffer:sl.obs.buf      offset:sl.obs.offset_bytes                           atIndex:1];
                [enc setBytes:&obs_cnt length:sizeof(obs_cnt) atIndex:2];
                dispatch_1d(enc, gpu_obs_f16 ? pso_copy_f16 : pso_copy_f32, obs_cnt);

                if (has_cobs) {
                    uint32_t c_cnt = B * slot_cobs_cols;
                    [enc setBuffer:prev_sl.critic_obs.buf offset:prev_sl.critic_obs.offset_bytes + T * step_cobs_bytes atIndex:0];
                    [enc setBuffer:sl.critic_obs.buf      offset:sl.critic_obs.offset_bytes                            atIndex:1];
                    [enc setBytes:&c_cnt length:sizeof(c_cnt) atIndex:2];
                    dispatch_1d(enc, gpu_obs_f16 ? pso_copy_f16 : pso_copy_f32, c_cnt);
                }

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
            if (!net.is_mlp()) {
                uint32_t h_cnt = L * B * H;
                [enc setBuffer:h_state.buf     offset:h_state.offset_bytes     atIndex:0];
                [enc setBuffer:sl.h0_saved.buf offset:sl.h0_saved.offset_bytes atIndex:1];
                [enc setBytes:&h_cnt length:sizeof(h_cnt) atIndex:2];
                dispatch_1d(enc, use_fp16 ? pso_copy_f16 : pso_copy_f32, h_cnt);
            }
            [enc endEncoding];
        }

        for (uint32_t t = 0; t < T; ++t) {
            const size_t tb_f32_off      = static_cast<size_t>(t) * B * sizeof(float);
            const size_t tb_act_off      = static_cast<size_t>(t) * B * act_stride * sizeof(uint32_t);
            const size_t tb_mask_off     = static_cast<size_t>(t) * step_mask_bytes;
            const size_t next_tb_f32_off = static_cast<size_t>(t + 1u) * B * sizeof(float);

            if (!self_play && !multi_pol) {
                ObsView ov = prep_gpu_obs(cmd, net, sl, t, -1);
                const Tensor* x_final = net.encode_rollout_body(
                    cmd, ov.buf, ov.off, ov.row_stride, ov.mat,
                    sl.dones.buf, sl.dones.offset_bytes + tb_f32_off,
                    h_state.buf, h_state.offset_bytes, h_layer_stride,
                    h_state.buf, h_state.offset_bytes
                );
                if (has_cobs) eval_rollout_ctde_critic(cmd, net, sl, t, -1, sl.values.buf, sl.values.offset_bytes + tb_f32_off);
                id<MTLComputeCommandEncoder> enc = prof_on ? kprof.encoder(cmd, "roll_heads") : [cmd computeCommandEncoder];
                net.encode_rollout_heads_sample(
                    enc, x_final,
                    policy_rngs.buf, policy_rngs.offset_bytes,
                    sl.actions.buf,  sl.actions.offset_bytes  + tb_act_off,
                    sl.logprobs.buf, sl.logprobs.offset_bytes + tb_f32_off,
                    sl.values.buf,   sl.values.offset_bytes   + tb_f32_off,
                    sl.masks.buf,    sl.masks.offset_bytes    + tb_mask_off,
                    has_mask, false
                );
                prof_switch(enc, cmd, "env_step");
                const bool bnd = zc_bound && (t + 1u == T);
                RolloutSlot& dsl = bnd ? next_sl : sl;
                const size_t d_ooff = bnd ? dsl.obs.offset_bytes        : (sl.obs.offset_bytes        + (t + 1u) * step_obs_bytes);
                const size_t d_moff = bnd ? dsl.masks.offset_bytes      : (sl.masks.offset_bytes      + (t + 1u) * step_mask_bytes);
                const size_t d_coff = bnd ? dsl.critic_obs.offset_bytes : (sl.critic_obs.offset_bytes + (t + 1u) * step_cobs_bytes);
                [enc setBuffer:env_states.buf   offset:env_states.offset_bytes                  atIndex:0];
                [enc setBuffer:sl.actions.buf   offset:sl.actions.offset_bytes + tb_act_off     atIndex:1];
                [enc setBuffer:dsl.obs.buf      offset:d_ooff                                   atIndex:2];
                [enc setBuffer:sl.rewards.buf   offset:sl.rewards.offset_bytes + tb_f32_off     atIndex:3];
                [enc setBuffer:sl.dones.buf     offset:sl.dones.offset_bytes + next_tb_f32_off  atIndex:4];
                [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes                atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc setBuffer:dsl.masks.buf      offset:d_moff                                 atIndex:7];
                [enc setBuffer:dsl.critic_obs.buf offset:d_coff                                 atIndex:8];
                dispatch_1d(enc, lenv.pso_env_step, gpu_step_threads);
                if (bnd) {
                    uint32_t dn_cnt = B;
                    [enc setBuffer:sl.dones.buf      offset:sl.dones.offset_bytes + next_tb_f32_off atIndex:0];
                    [enc setBuffer:next_sl.dones.buf offset:next_sl.dones.offset_bytes              atIndex:1];
                    [enc setBytes:&dn_cnt length:sizeof(dn_cnt) atIndex:2];
                    dispatch_1d(enc, pso_copy_f32, dn_cnt);
                }
                [enc endEncoding];
            } else {
                const uint32_t nslices = self_play ? 2u : num_pols;
                const Tensor* xf_arr[MAX_POLICIES] = {};
                for (uint32_t sl_i = 0; sl_i < nslices; ++sl_i) {
                    const PufferNet& pnet = (self_play && sl_i == 1u) ? *opp_cur : nets[sl_i];
                    const size_t elem_off = static_cast<size_t>(sl_i) * rollout_batch;
                    ObsView ov = prep_gpu_obs(cmd, pnet, sl, t, static_cast<int>(sl_i));
                    xf_arr[sl_i] = pnet.encode_rollout_body(
                        cmd, ov.buf, ov.off, ov.row_stride, ov.mat,
                        sl.dones.buf, sl.dones.offset_bytes + tb_f32_off + elem_off * sizeof(float),
                        h_state.buf, h_state.offset_bytes + sl_i * slice_h_bytes, h_layer_stride,
                        h_state.buf, h_state.offset_bytes + sl_i * slice_h_bytes
                    );
                    if (has_cobs && !(self_play && sl_i == 1u)) {
                        eval_rollout_ctde_critic(cmd, pnet, sl, t, static_cast<int>(sl_i),
                                                 sl.values.buf, sl.values.offset_bytes + tb_f32_off + elem_off * sizeof(float));
                    }
                }
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                for (uint32_t sl_i = 0; sl_i < nslices; ++sl_i) {
                    const PufferNet& pnet = (self_play && sl_i == 1u) ? *opp_cur : nets[sl_i];
                    const size_t elem_off = static_cast<size_t>(sl_i) * rollout_batch;
                    pnet.encode_rollout_heads_sample(
                        enc, xf_arr[sl_i],
                        policy_rngs.buf, policy_rngs.offset_bytes + elem_off * sizeof(Pcg32),
                        sl.actions.buf,  sl.actions.offset_bytes  + tb_act_off + elem_off * act_stride * sizeof(uint32_t),
                        sl.logprobs.buf, sl.logprobs.offset_bytes + tb_f32_off + elem_off * sizeof(float),
                        sl.values.buf,   sl.values.offset_bytes   + tb_f32_off + elem_off * sizeof(float),
                        sl.masks.buf,    sl.masks.offset_bytes    + tb_mask_off + elem_off * mask_cols,
                        has_mask, false
                    );
                }
                const bool bnd = zc_bound && (t + 1u == T);
                RolloutSlot& dsl = bnd ? next_sl : sl;
                const size_t d_ooff = bnd ? dsl.obs.offset_bytes        : (sl.obs.offset_bytes        + (t + 1u) * step_obs_bytes);
                const size_t d_moff = bnd ? dsl.masks.offset_bytes      : (sl.masks.offset_bytes      + (t + 1u) * step_mask_bytes);
                const size_t d_coff = bnd ? dsl.critic_obs.offset_bytes : (sl.critic_obs.offset_bytes + (t + 1u) * step_cobs_bytes);
                [enc setBuffer:env_states.buf   offset:env_states.offset_bytes                  atIndex:0];
                [enc setBuffer:sl.actions.buf   offset:sl.actions.offset_bytes + tb_act_off     atIndex:1];
                [enc setBuffer:dsl.obs.buf      offset:d_ooff                                   atIndex:2];
                [enc setBuffer:sl.rewards.buf   offset:sl.rewards.offset_bytes + tb_f32_off     atIndex:3];
                [enc setBuffer:sl.dones.buf     offset:sl.dones.offset_bytes + next_tb_f32_off  atIndex:4];
                [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes                atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc setBuffer:dsl.masks.buf      offset:d_moff                                 atIndex:7];
                [enc setBuffer:dsl.critic_obs.buf offset:d_coff                                 atIndex:8];
                dispatch_1d(enc, lenv.pso_env_step, gpu_step_threads);
                if (bnd) {
                    uint32_t dn_cnt = B;
                    [enc setBuffer:sl.dones.buf      offset:sl.dones.offset_bytes + next_tb_f32_off atIndex:0];
                    [enc setBuffer:next_sl.dones.buf offset:next_sl.dones.offset_bytes              atIndex:1];
                    [enc setBytes:&dn_cnt length:sizeof(dn_cnt) atIndex:2];
                    dispatch_1d(enc, pso_copy_f32, dn_cnt);
                }
                [enc endEncoding];
            }
        }

        // Bootstrap value on (obs[T], dones[T]) for all learner policy slices (unused under --gae-recompute)
        RolloutSlot& boot_sl = zc_bound ? next_sl : sl;
        const uint32_t boot_t = zc_bound ? 0u : T;
        for (uint32_t pol = 0; !cfg.gae_recompute && pol < num_pols; ++pol) {
            const int sl_arg = (self_play || multi_pol) ? static_cast<int>(pol) : -1;
            const size_t elem_off = static_cast<size_t>(pol) * rollout_batch;
            if (has_cobs) {
                eval_rollout_ctde_critic(cmd, nets[pol], boot_sl, boot_t, sl_arg,
                                         sl.last_value.buf, sl.last_value.offset_bytes + elem_off * sizeof(float));
            } else {
                ObsView bov = prep_gpu_obs(cmd, nets[pol], boot_sl, boot_t, sl_arg);
                const Tensor* x_boot = nets[pol].encode_rollout_body(
                    cmd, bov.buf, bov.off, bov.row_stride, bov.mat,
                    sl.dones.buf, sl.dones.offset_bytes + (static_cast<size_t>(T) * B + elem_off) * sizeof(float),
                    h_state.buf, h_state.offset_bytes + pol * slice_h_bytes, h_layer_stride,
                    h_boot.buf,  h_boot.offset_bytes  + pol * slice_h_bytes
                );
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                nets[pol].encode_rollout_critic_boot(enc, x_boot, sl.last_value.buf,
                                                     sl.last_value.offset_bytes + elem_off * sizeof(float));
                [enc endEncoding];
            }
        }
    };

    // Helper: CPU Zero-Copy UMA Single-CmdBuf MTLSharedEvent Ping-Pong Rollout
    // Encodes ALL T rollout steps + Bootstrap into ONE MTLCommandBuffer synchronized via MTLSharedEvent
    // (eliminating 2*T Metal command-buffer commits + waitUntilCompleted kernel-driver round-trips!).
    auto run_cpu_rollout = [&](uint32_t slot_idx, uint32_t prev_slot_idx, bool copy_from_prev, double& sync_accum_ms) {
        RolloutSlot& sl = slots[slot_idx];
        RolloutSlot& prev_sl = slots[prev_slot_idx];
        if (copy_from_prev) {
            std::memcpy(sl.obs.raw_ptr, reinterpret_cast<uint8_t*>(prev_sl.obs.raw_ptr) + T * step_obs_bytes, step_obs_bytes);
            if (has_cobs) {
                std::memcpy(sl.critic_obs.raw_ptr, reinterpret_cast<uint8_t*>(prev_sl.critic_obs.raw_ptr) + T * step_cobs_bytes, step_cobs_bytes);
            }
            std::memcpy(sl.dones.host_ptr, prev_sl.dones.host_ptr + static_cast<size_t>(T) * B, static_cast<size_t>(B) * sizeof(float));
            if (has_mask) {
                std::memcpy(sl.masks.raw_ptr, reinterpret_cast<uint8_t*>(prev_sl.masks.raw_ptr) + T * step_mask_bytes, step_mask_bytes);
            }
        }
        std::atomic_thread_fence(std::memory_order_release);

        auto encode_cpu_slice = [&](id<MTLCommandBuffer> cmd, uint32_t t, uint32_t sl_i, const PufferNet& pnet, bool sync_opp) {
            const size_t base_elem = static_cast<size_t>(t) * B + static_cast<size_t>(sl_i) * rollout_batch;
            if (use_fp16 && pnet.is_mlp() && !has_frontend && !has_cobs) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (sync_opp) pnet.encode_sync_weights_to_fp16(enc);
                const size_t src_off = sl.obs.offset_bytes + t * step_obs_bytes + static_cast<size_t>(sl_i) * slice_obs_bytes;
                BiasActParams bp{rollout_batch, obs_dim, obs_dim_pad, pnet.has_obs_rms ? 1.0f : 0.0f};
                [enc setBuffer:sl.obs.buf           offset:src_off                      atIndex:0];
                [enc setBuffer:pnet.r_obs_work.buf  offset:pnet.r_obs_work.offset_bytes atIndex:1];
                [enc setBuffer:pnet.rms_mean.buf    offset:pnet.rms_mean.offset_bytes   atIndex:2];
                [enc setBuffer:pnet.rms_inv_std.buf offset:pnet.rms_inv_std.offset_bytes atIndex:3];
                [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                dispatch_2d(enc, pnet.pso_cast_obs, obs_dim_pad, rollout_batch, 32u, 8u);
                const Tensor* xf = pnet.encode_rollout_mlp_in_enc(enc, pnet.r_obs_work.buf, pnet.r_obs_work.offset_bytes);
                pnet.encode_rollout_heads_sample(
                    enc, xf,
                    policy_rngs.buf, policy_rngs.offset_bytes + static_cast<size_t>(sl_i) * rollout_batch * sizeof(Pcg32),
                    sl.actions.buf,  sl.actions.offset_bytes  + base_elem * act_stride * sizeof(uint32_t),
                    sl.logprobs.buf, sl.logprobs.offset_bytes + base_elem * sizeof(float),
                    sl.values.buf,   sl.values.offset_bytes   + base_elem * sizeof(float),
                    sl.masks.buf,    sl.masks.offset_bytes    + base_elem * mask_cols,
                    has_mask, false
                );
                [enc endEncoding];
                return;
            }
            if (sync_opp && use_fp16) {
                id<MTLComputeCommandEncoder> senc = [cmd computeCommandEncoder];
                pnet.encode_sync_weights_to_fp16(senc);
                [senc endEncoding];
            }
            ObsView ov = prep_cpu_obs(cmd, pnet, sl, t, sl_i);
            const Tensor* x_final = pnet.encode_rollout_body(
                cmd, ov.buf, ov.off, ov.row_stride, ov.mat,
                sl.dones.buf, sl.dones.offset_bytes + base_elem * sizeof(float),
                h_state.buf, h_state.offset_bytes + sl_i * slice_h_bytes, h_layer_stride,
                h_state.buf, h_state.offset_bytes + sl_i * slice_h_bytes
            );
            if (has_cobs && !sync_opp) {
                eval_rollout_ctde_critic(cmd, pnet, sl, t, static_cast<int>(sl_i),
                                         sl.values.buf, sl.values.offset_bytes + base_elem * sizeof(float));
            }
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            pnet.encode_rollout_heads_sample(
                enc, x_final,
                policy_rngs.buf, policy_rngs.offset_bytes + static_cast<size_t>(sl_i) * rollout_batch * sizeof(Pcg32),
                sl.actions.buf,  sl.actions.offset_bytes  + base_elem * act_stride * sizeof(uint32_t),
                sl.logprobs.buf, sl.logprobs.offset_bytes + base_elem * sizeof(float),
                sl.values.buf,   sl.values.offset_bytes   + base_elem * sizeof(float),
                sl.masks.buf,    sl.masks.offset_bytes    + base_elem * mask_cols,
                has_mask, false
            );
            [enc endEncoding];
        };

        auto encode_cpu_boot_slice = [&](id<MTLCommandBuffer> cmd, uint32_t sl_i, const PufferNet& pnet) {
            const size_t base_elem = static_cast<size_t>(T) * B + static_cast<size_t>(sl_i) * rollout_batch;
            const size_t out_v_off = sl.last_value.offset_bytes + static_cast<size_t>(sl_i) * rollout_batch * sizeof(float);
            if (has_cobs) {
                eval_rollout_ctde_critic(cmd, pnet, sl, T, static_cast<int>(sl_i), sl.last_value.buf, out_v_off);
            } else {
                ObsView ov = prep_cpu_obs(cmd, pnet, sl, T, sl_i);
                const Tensor* x_boot = pnet.encode_rollout_body(
                    cmd, ov.buf, ov.off, ov.row_stride, ov.mat,
                    sl.dones.buf, sl.dones.offset_bytes + base_elem * sizeof(float),
                    h_state.buf, h_state.offset_bytes + sl_i * slice_h_bytes, h_layer_stride,
                    h_boot.buf,  h_boot.offset_bytes  + sl_i * slice_h_bytes
                );
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                pnet.encode_rollout_critic_boot(enc, x_boot, sl.last_value.buf, out_v_off);
                [enc endEncoding];
            }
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
            penv.critic_obs     = has_cobs ? (sl.critic_obs.host_ptr + static_cast<size_t>(t + 1u) * B * c_obs_dim) : nullptr;
            penv.critic_obs_dim = c_obs_dim;
            penv.difficulty     = cur_difficulty;
            return penv;
        };

        auto wait_gpu_event = [&](uint64_t val) {
            double sw = now_sec();
            if (@available(macOS 12.0, *)) {
                [cpu_ev_gpu waitUntilSignaledValue:val timeoutMS:30000ULL];
            } else {
                while (cpu_ev_gpu.signaledValue < val) {}
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            sync_accum_ms += (now_sec() - sw) * 1000.0;
        };

        // Save the initial hidden state before encoding the first half step.
        id<MTLCommandBuffer> cmdRoll = [ctx.queue commandBufferWithUnretainedReferences];
        if (!net.is_mlp()) {
            id<MTLBlitCommandEncoder> blit = [cmdRoll blitCommandEncoder];
            [blit copyFromBuffer:h_state.buf sourceOffset:h_state.offset_bytes
                        toBuffer:sl.h0_saved.buf destinationOffset:sl.h0_saved.offset_bytes
                            size:h_state.byte_size()];
            [blit endEncoding];
        }

        // A long CPU step must not leave the GPU waiting inside an active command buffer.
        if (half_buffers) {
            [cmdRoll commit];
            const auto commit_half = [&](uint32_t k) {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
                if (k < 2u * T) encode_cpu_slice(cmd, k / 2u, k % 2u, net, false);
                else            encode_cpu_boot_slice(cmd, k % 2u, net);
                [cmd commit];
                return cmd;
            };
            const auto wait_half = [&](id<MTLCommandBuffer> cmd) {
                const double start = now_sec();
                [cmd waitUntilCompleted];
                sync_accum_ms += (now_sec() - start) * 1000.0;
                if (cmd.status == MTLCommandBufferStatusCompleted) return;
                std::fprintf(stderr, "[metalpuffer] FATAL: a rollout step failed on the GPU: %s\n",
                             cmd.error ? [[cmd.error localizedDescription] UTF8String] : "unknown error");
                std::exit(1);
            };
            id<MTLCommandBuffer> halves[2] = {commit_half(0u), commit_half(1u)};
            for (uint32_t k = 0; k < 2u * T; ++k) {
                wait_half(halves[k % 2u]);
                step_cpu_slice(lenv, make_penv(k / 2u), (k % 2u) * B_half, B_half);
                halves[k % 2u] = commit_half(k + 2u);
            }
            return;
        }

        const uint64_t g0 = ev_gpu_seq;
        const uint64_t c0 = ev_cpu_seq;

        if (!self_play && !multi_pol) {
            // GPU half 0 at t=0
            encode_cpu_slice(cmdRoll, 0u, 0u, net, false);
            [cmdRoll encodeSignalEvent:cpu_ev_gpu value:++ev_gpu_seq];

            for (uint32_t t = 0; t < T; ++t) {
                if (t > 0u) [cmdRoll encodeWaitForEvent:cpu_ev_cpu value:(c0 + 2ULL * t)];
                encode_cpu_slice(cmdRoll, t, 1u, net, false);
                [cmdRoll encodeSignalEvent:cpu_ev_gpu value:++ev_gpu_seq];

                if (t + 1u < T) {
                    [cmdRoll encodeWaitForEvent:cpu_ev_cpu value:(c0 + 2ULL * t + 1ULL)];
                    encode_cpu_slice(cmdRoll, t + 1u, 0u, net, false);
                    [cmdRoll encodeSignalEvent:cpu_ev_gpu value:++ev_gpu_seq];
                }
            }
            // Bootstrap A (after CPU finishes (T-1, A)) & Bootstrap B (after CPU finishes (T-1, B))
            [cmdRoll encodeWaitForEvent:cpu_ev_cpu value:(c0 + 2ULL * T - 1ULL)];
            encode_cpu_boot_slice(cmdRoll, 0u, net);
            [cmdRoll encodeWaitForEvent:cpu_ev_cpu value:(c0 + 2ULL * T)];
            encode_cpu_boot_slice(cmdRoll, 1u, net);
            [cmdRoll commit];

            // Concurrent CPU P-core ping-pong stepping
            wait_gpu_event(g0 + 1ULL);
            for (uint32_t t = 0; t < T; ++t) {
                PufferEnv penv = make_penv(t);
                step_cpu_slice(lenv, penv, 0u, B_half);
                std::atomic_thread_fence(std::memory_order_release);
                cpu_ev_cpu.signaledValue = c0 + 2ULL * t + 1ULL;

                wait_gpu_event(g0 + 2ULL * t + 2ULL);
                step_cpu_slice(lenv, penv, B_half, B_half);
                std::atomic_thread_fence(std::memory_order_release);
                cpu_ev_cpu.signaledValue = c0 + 2ULL * t + 2ULL;

                if (t + 1u < T) wait_gpu_event(g0 + 2ULL * t + 3ULL);
            }
            ev_cpu_seq = c0 + 2ULL * T;
        } else {
            const uint32_t nslices = self_play ? 2u : num_pols;
            for (uint32_t t = 0; t < T; ++t) {
                if (t > 0u) [cmdRoll encodeWaitForEvent:cpu_ev_cpu value:(c0 + static_cast<uint64_t>(t))];
                for (uint32_t sl_i = 0; sl_i < nslices; ++sl_i) {
                    const PufferNet& pnet = (self_play && sl_i == 1u) ? *opp_cur : nets[sl_i];
                    encode_cpu_slice(cmdRoll, t, sl_i, pnet, self_play && sl_i == 1u && t == 0u);
                }
                [cmdRoll encodeSignalEvent:cpu_ev_gpu value:++ev_gpu_seq];
            }
            [cmdRoll encodeWaitForEvent:cpu_ev_cpu value:(c0 + static_cast<uint64_t>(T))];
            uint32_t boot_slices = self_play ? 1u : num_pols;
            for (uint32_t sl_i = 0; sl_i < boot_slices; ++sl_i) {
                encode_cpu_boot_slice(cmdRoll, sl_i, multi_pol ? nets[sl_i] : net);
            }
            [cmdRoll commit];

            for (uint32_t t = 0; t < T; ++t) {
                wait_gpu_event(g0 + static_cast<uint64_t>(t) + 1ULL);
                PufferEnv penv = make_penv(t);
                step_cpu_slice(lenv, penv, 0u, B);
                std::atomic_thread_fence(std::memory_order_release);
                cpu_ev_cpu.signaledValue = c0 + static_cast<uint64_t>(t) + 1ULL;
            }
            ev_cpu_seq = c0 + static_cast<uint64_t>(T);
        }
    };

    RndModule rnd;
    if (cfg.rnd_coef > 0.0f) {
        rnd.init(ctx, obs_dim, T * B, rank_seed + 1337ULL, true);
    }

    auto encode_gae = [&](id<MTLCommandBuffer> cmd, uint32_t slot_idx) {
        if (cfg.gae_recompute && !rnd.enabled) return;
        RolloutSlot& sl = slots[slot_idx];
        id<MTLComputeCommandEncoder> enc = prof_on ? nil : [cmd computeCommandEncoder];
        prof_switch(enc, cmd, "gae");
        if (rnd.enabled) {
            rnd.encode_step_and_update(
                enc,
                sl.obs.buf, sl.obs.offset_bytes + step_obs_bytes,
                gpu_obs_f16,
                use_rms,
                nets[0].rms_mean.buf, nets[0].rms_mean.offset_bytes,
                nets[0].rms_inv_std.buf, nets[0].rms_inv_std.offset_bytes,
                sl.rewards.buf, sl.rewards.offset_bytes,
                T * B,
                cfg.rnd_coef, cfg.rnd_lr
            );
        }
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

    const bool contiguous_mb = !cpu_mingru_wanted && (cfg.num_minibatches == 1u) && !self_play && !multi_pol &&
                               !use_rms && !use_kl_ref &&
                               (gpu_obs_f16 || (!use_fp16 && obs_dim == obs_dim_pad)) &&
                               (!has_cobs || gpu_obs_f16 || (!use_fp16 && c_obs_dim == c_obs_pad));

    float cur_ent_coef  = cfg.ent_coef;
    float cur_clip_coef = cfg.clip_coef;
    float cur_lr_base   = cfg.lr;

    DistCtx dist;
    if (!dist.init(cfg, nets, num_pols, ctx)) {
        return result;
    }
    if (dist.enabled && dist.is_pbt) {
        dist.pbt_init_hyperparams(cur_lr_base, cur_ent_coef, cur_clip_coef, cfg.seed);
    }

    uint64_t adam_steps[MAX_POLICIES] = {};
    // --opt muon: the weight matrices' optimizer, and its rate for the iteration being encoded.
    MuonOpt muon;
    float   cur_muon_lr = cfg.muon_lr;
    std::vector<float> input_gains;
    if (!cfg.muon_input_gains.empty() && net.entity.enabled()) {
        std::fprintf(stderr, "[metalpuffer] --muon-input-gains requires a plain encoder. "
                             "Entity encoders consume pooled features.\n");
        return result;
    }
    if (!parse_muon_gains(cfg.muon_input_gains, net.enc_in_dim, &input_gains)) {
        std::fprintf(stderr, "[metalpuffer] --muon-input-gains needs COUNTxGAIN groups totaling %u inputs, "
                             "each gain in (0,4096]\n", net.enc_in_dim);
        return result;
    }
    if (!input_gains.empty() && !cfg.quiet) {
        std::fprintf(stderr, "[metalpuffer] Muon encoder gains %s\n", cfg.muon_input_gains.c_str());
    }
    if (cfg.opt == OptKind::Muon && !muon.init(ctx, net, cfg.muon_scope, input_gains)) {
        std::fprintf(stderr, "[metalpuffer] --opt muon requires a plain or entity encoder without separate "
                             "critic observations.\n");
        return result;
    }
    // Command buffers when the CPU share splits a minibatch (cpu_share.hpp). cmd_after_v names the CPU job whose row
    // the current buffer reads: that buffer is enqueued in order but committed by the share once the row is written.
    uint64_t cmd_after_v = 0, inflight_after_v = 0;
    // Lag: the job deferred from the last iteration's first minibatch (0 = none) and its samples; the one this
    // iteration defers, submitted when the iteration's buffers end (its ready signal is the iteration's last command).
    const bool cpu_lag = cpu_lag_cfg && cpu_share != nullptr;
    const bool mg_lag  = mg_lag_cfg && cpu_mingru_share != nullptr;
    const bool any_lag = cpu_lag || mg_lag;
    bool       lag_defer_ok = false;  // set per iteration: the last one defers nothing
    uint64_t   lag_prev_v = 0;
    uint32_t   lag_prev_n = 0;
    bool       lag_next_pending = false;
    CpuPpoJob  lag_next{};
    const uint32_t* lag_next_perm = nullptr;  // its permutation segment, copied on submit
    uint32_t   lag_next_perm_len = 0;
    uint64_t        mg_lag_prev_v = 0;
    uint32_t        mg_lag_prev_mb = 0;
    bool            mg_lag_next_pending = false;
    CpuMinGruJob    mg_lag_next{};
    const uint32_t* mg_lag_next_perm = nullptr;
    uint32_t        mg_lag_next_perm_len = 0;
    auto submit_lag = [&](id<MTLCommandBuffer> cb) {
        lag_prev_v = 0;
        lag_prev_n = 0;
        if (lag_next_pending) {
            lag_next_pending = false;
            lag_prev_v = cpu_share->submit(lag_next, CpuShareKind::Lag, lag_next_perm, lag_next_perm_len);
            lag_prev_n = lag_next.n_end - lag_next.n_begin;
            [cb encodeSignalEvent:cpu_share->ready_event() value:lag_prev_v];
        }
        mg_lag_prev_v  = 0;
        mg_lag_prev_mb = 0;
        if (mg_lag_next_pending) {
            mg_lag_next_pending = false;
            mg_lag_prev_v  = cpu_mingru_share->submit(mg_lag_next, MinGruShareKind::Lag, mg_lag_next_perm, mg_lag_next_perm_len);
            mg_lag_prev_mb = mg_lag_next.seq_end - mg_lag_next.seq_begin;
            [cb encodeSignalEvent:cpu_mingru_share->ready_event() value:mg_lag_prev_v];
        }
    };
    auto wait_share_committed = [&](uint64_t v) {
        if (v == 0u) return;
        if (cpu_mingru_share) cpu_mingru_share->wait_committed(v);
        else if (cpu_share) cpu_share->wait_committed(v);
    };
    auto commit_cmd = [&](id<MTLCommandBuffer> cb) -> uint64_t {  // returns the job the buffer waits for, or 0
        const uint64_t v = cmd_after_v;
        cmd_after_v = 0;
        if (v != 0u) {
            if (cpu_mingru_share) cpu_mingru_share->commit_after(v, cb);
            else cpu_share->commit_after(v, cb);
        } else {
            [cb commit];
        }
        return v;
    };
    auto next_cmd = [&](id<MTLCommandBuffer> cb) -> id<MTLCommandBuffer> {
        if (prof_on) kprof.record_split(cb);
        commit_cmd(cb);
        id<MTLCommandBuffer> next = [ctx.queue commandBufferWithUnretainedReferences];
        [next enqueue];  // holds its place in the queue while it may wait for the CPU
        return next;
    };

    // The minibatch's advantage mean and deviation, into its metrics entry for the loss kernel to normalise by.
    auto encode_adv_stats = [&](id<MTLComputeCommandEncoder> enc, const Tensor& adv, const Tensor& met_t,
                                size_t metrics_off, const PpoLossParams& pp) {
        if (pp.normalize_adv == 0u) return;
        [enc setBuffer:adv.buf          offset:adv.offset_bytes          atIndex:0];
        [enc setBuffer:adv_partials.buf offset:adv_partials.offset_bytes atIndex:1];
        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
        dispatch_groups(enc, pso_adv_p1, 64u, 256u);

        [enc setBuffer:adv_partials.buf offset:adv_partials.offset_bytes atIndex:0];
        [enc setBuffer:met_t.buf        offset:metrics_off               atIndex:1];
        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
        dispatch_groups(enc, pso_adv_p2, 1u, 64u);
    };

    auto encode_ppo_train = [&](__strong id<MTLCommandBuffer>& cmd, uint32_t slot_idx, uint32_t buf_idx, float cur_lr) {
        RolloutSlot& sl = slots[slot_idx];
        const float ppo_grad_scale = use_fp16 ? 1.0f : (1.0f / static_cast<float>(N_mb));
        const Tensor& perm_t = perm_tensor[buf_idx];
        const Tensor& met_t  = metrics_array[buf_idx];

        for (uint32_t pol = 0; pol < num_pols; ++pol) {
            const PufferNet& pnet = nets[pol];
            const uint32_t padded_params = pnet.padded_param_count();
            const bool apply_kl = use_kl_ref && (pol == 0u);

            PpoLossParams pp{};
            pp.N               = N_mb;
            pp.actor_out_dim   = O;
            pp.actor_out_pad   = O_pad;
            pp.normalize_adv   = cfg.adv_norm ? 1u : 0u;
            pp.action_type     = act_spec.action_type;
            pp.action_branches = act_spec.action_branches;
            pp.use_action_mask = has_mask ? 1u : 0u;
            pp.use_symlog      = pnet.use_symlog ? 1u : 0u;
            pp.clip_coef       = cur_clip_coef;
            pp.vf_clip_coef    = cfg.vf_clip_coef;
            pp.vf_coef         = cfg.vf_coef;
            pp.ent_coef        = cur_ent_coef;
            pp.grad_scale      = ppo_grad_scale;
            pp.kl_coef         = apply_kl ? cfg.kl_coef : 0.0f;
            pp.hl_gauss        = pnet.hl_gauss ? 1u : 0u;
            for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) pp.branch_sizes[i] = act_spec.branch_sizes[i];

            // "FlashPPO" SRAM-Fused Training Mega-Kernel Fast Path (H=64 K<=128 / H=128 K<=64, L=1, R=1..4, O<=12)
            // Looped blocks cache their half activations in the slice workspace for the backward pass.
            if (gpu_obs_f16 && pnet.can_flash_ppo() && flash_tg_ok && !apply_kl &&
                (!cfg.gae_recompute || pnet.hidden_size == 64u)) {
                const uint32_t slice_stride = padded_params + 8u;
                const uint32_t cache_floats = pnet.is_looped_mlp() ? (MAX_LOOP_DEPTH * 2048u) : 0u;
                const uint32_t max_sl = static_cast<uint32_t>(pnet.t_dw_partials.numel / (slice_stride + cache_floats));
                const uint32_t num_slices = std::max(1u, std::min({std::max(1u, flash_max_slices), (N_mb + 31u) / 32u, max_sl}));
                const uint32_t is_contig = flash_contiguous ? 1u : 0u;

                id<MTLComputeCommandEncoder> enc = prof_on ? nil : [cmd computeCommandEncoder];
                for (uint32_t e = 0; e < cfg.update_epochs; ++e) {
                    const size_t perm_off = perm_t.offset_bytes + (static_cast<size_t>(pol) * cfg.update_epochs + e) * B_train * sizeof(uint32_t);
                    for (uint32_t mbi = 0; mbi < cfg.num_minibatches; ++mbi) {
                        adam_steps[pol] += 1ULL;
                        const uint32_t m_idx = pol * total_updates_per_iter + e * cfg.num_minibatches + mbi;
                        const size_t metrics_off = met_t.offset_bytes + static_cast<size_t>(m_idx) * sizeof(PpoMetricsBuf);

                        FlashPpoParams fp{};
                        fp.T              = T;
                        fp.B_total        = B;
                        fp.MB             = MB;
                        fp.mb_offset      = mbi * MB;
                        fp.obs_dim        = obs_dim;
                        fp.obs_dim_pad    = obs_dim_pad;
                        fp.use_obs_rms    = use_rms ? 1u : 0u;
                        fp.contiguous     = is_contig;
                        fp.num_slices     = num_slices;
                        fp.padded_params  = padded_params;
                        fp.w_enc_off      = static_cast<uint32_t>(pnet.W_enc.offset_bytes           >> 2u);
                        fp.b_enc_off      = static_cast<uint32_t>(pnet.b_enc.offset_bytes           >> 2u);
                        fp.w_blk_off      = static_cast<uint32_t>(pnet.layers[0].W_blk.offset_bytes >> 2u);
                        fp.b_blk_off      = static_cast<uint32_t>(pnet.layers[0].b_blk.offset_bytes >> 2u);
                        fp.b_loop_off     = pnet.is_looped_mlp() ? static_cast<uint32_t>(pnet.layers[0].b_loop.offset_bytes >> 2u) : 0u;
                        fp.g_loop_off     = pnet.is_looped_mlp() ? static_cast<uint32_t>(pnet.layers[0].g_loop.offset_bytes >> 2u) : 0u;
                        fp.w_act_off      = static_cast<uint32_t>(pnet.W_actor.offset_bytes         >> 2u);
                        fp.b_act_off      = static_cast<uint32_t>(pnet.b_actor.offset_bytes         >> 2u);
                        fp.w_crt_off      = static_cast<uint32_t>(pnet.W_critic.offset_bytes        >> 2u);
                        fp.b_crt_off      = static_cast<uint32_t>(pnet.b_critic.offset_bytes        >> 2u);
                        fp.log_std_off    = static_cast<uint32_t>(pnet.log_std.offset_bytes         >> 2u);
                        fp.w_enc_t_off    = pnet.w_enc_t_f16_off;
                        fp.w_blk_t_off    = pnet.w_blk_t_f16_off;
                        fp.loop_depth     = pnet.loop_depth;
                        fp.adv_contiguous = cfg.gae_recompute ? 1u : 0u;

                        const Tensor& adv_src = cfg.gae_recompute ? mb_adv : sl.advantages;
                        const Tensor& ret_src = cfg.gae_recompute ? mb_ret : sl.returns;

                        if (cfg.gae_recompute) {
                            prof_switch(enc, cmd, "gae_mb");
                            const bool reuse_rollout_vals = (e == 0u && mbi == 0u && !use_rms && !cpu_lag);
                            if (!reuse_rollout_vals) {
                                [enc setBuffer:sl.obs.buf                 offset:sl.obs.offset_bytes              atIndex:0];
                                [enc setBuffer:perm_t.buf                 offset:perm_off                         atIndex:1];
                                [enc setBuffer:pnet.weights_f16_arena.buf offset:0                                atIndex:2];
                                [enc setBuffer:pnet.weights_arena.buf     offset:0                                atIndex:3];
                                [enc setBuffer:pnet.rms_mean.buf          offset:pnet.rms_mean.offset_bytes       atIndex:4];
                                [enc setBuffer:pnet.rms_inv_std.buf       offset:pnet.rms_inv_std.offset_bytes    atIndex:5];
                                [enc setBuffer:pnet.t_values.buf          offset:pnet.t_values.offset_bytes       atIndex:6];
                                [enc setBytes:&fp length:sizeof(fp) atIndex:7];
                                dispatch_groups(enc, pso_flash_val_fwd, std::min(40u, (N_mb + 31u) / 32u), 256u);
                            }

                            const Tensor& val_src = reuse_rollout_vals ? sl.values : pnet.t_values;
                            const uint32_t gae_flags = (cfg.clamp_rewards ? 1u : 0u) | (reuse_rollout_vals ? 2u : 0u);
                            const GaeMbParams gmp{T, B, MB, mbi * MB, is_contig, gae_flags, cfg.gamma, cfg.gae_lambda};
                            [enc setBuffer:sl.rewards.buf offset:sl.rewards.offset_bytes atIndex:0];
                            [enc setBuffer:sl.dones.buf   offset:sl.dones.offset_bytes   atIndex:1];
                            [enc setBuffer:perm_t.buf     offset:perm_off                atIndex:2];
                            [enc setBuffer:val_src.buf    offset:val_src.offset_bytes    atIndex:3];
                            [enc setBuffer:mb_adv.buf     offset:mb_adv.offset_bytes     atIndex:4];
                            [enc setBuffer:mb_ret.buf     offset:mb_ret.offset_bytes     atIndex:5];
                            [enc setBytes:&gmp length:sizeof(gmp) atIndex:6];
                            dispatch_1d(enc, pso_gae_mb, MB);

                            if (pp.normalize_adv != 0u) {
                                encode_adv_stats(enc, mb_adv, met_t, metrics_off, pp);
                            }
                        } else if (pp.normalize_adv != 0u) {
                            // 1. Direct advantage stats (zero gather!; skipped when --no-adv-norm)
                            prof_switch(enc, cmd, "adv_stats");
                            [enc setBuffer:sl.advantages.buf offset:sl.advantages.offset_bytes atIndex:0];
                            [enc setBuffer:perm_t.buf        offset:perm_off                   atIndex:1];
                            [enc setBuffer:adv_partials.buf  offset:adv_partials.offset_bytes  atIndex:2];
                            [enc setBytes:&fp length:sizeof(fp) atIndex:3];
                            dispatch_groups(enc, pso_adv_perm_p1, 64u, 256u);

                            [enc setBuffer:adv_partials.buf offset:adv_partials.offset_bytes atIndex:0];
                            [enc setBuffer:met_t.buf        offset:metrics_off               atIndex:1];
                            [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                            dispatch_groups(enc, pso_adv_p2, 1u, 64u);
                        }

                        // The CPU share (cpu_share.hpp). Sync: the CPU trains samples [n_gpu, N_mb) while FlashPPO
                        // trains the rest; the buffer that wrote the adv stats (and the last update) ends with the
                        // ready signal, FlashPPO's part gets a buffer of its own, and the reduce starts a buffer the
                        // share commits once the CPU's row is written. Lag (the first minibatch, MP_CPU_LAG): the tail
                        // [n_gpu, N_mb) is deferred to the next iteration, and this update adds the samples the last
                        // iteration deferred, which the CPU has been training since that iteration ended.
                        const bool     lag_mb  = cpu_lag && pol == 0u && e == 0u && mbi == 0u;
                        const bool     can_cpu = cpu_share && pol == 0u && (!lag_mb || lag_defer_ok);
                        const uint32_t n_split = can_cpu ? cpu_share->gpu_samples(N_mb, lag_mb ? CpuShareKind::Lag
                                                                                                 : CpuShareKind::Sync)
                                                         : N_mb;
                        // The update averages over its samples: a first minibatch whose GPU part rounds down to no
                        // tile, with nothing deferred into it, is not split (tiny minibatches only).
                        const uint32_t n_gpu   = (lag_mb && n_split == 0u && lag_prev_n == 0u) ? N_mb : n_split;
                        const bool     sync    = !lag_mb && n_gpu < N_mb;
                        const uint32_t n_cpu   = sync ? (N_mb - n_gpu) : (lag_mb ? lag_prev_n : 0u);
                        const uint64_t cpu_v   = sync ? cpu_share->submit(cpu_ppo_job(sl, adv_src, ret_src, perm_t, perm_off,
                                                                                      met_t, metrics_off, pnet, fp, pp, n_gpu,
                                                                                      cpu_share->row()),
                                                                          CpuShareKind::Sync)
                                                      : (lag_mb ? lag_prev_v : 0u);
                        if (lag_mb && n_gpu < N_mb) {
                            lag_next          = cpu_ppo_job(sl, adv_src, ret_src, perm_t, perm_off, met_t, metrics_off,
                                                            pnet, fp, pp, n_gpu, cpu_share->row());
                            lag_next.vtrace_lag = cfg.vtrace_lag ? 1u : 0u;
                            lag_next_perm     = fp.contiguous ? nullptr : lag_next.perm + fp.mb_offset;
                            lag_next_perm_len = fp.contiguous ? 0u : MB;
                            lag_next_pending  = true;
                        }
                        PpoLossParams  pp_gpu = pp;
                        FlashPpoParams fp_gpu = fp;
                        pp_gpu.N          = n_gpu;
                        fp_gpu.num_slices = std::min(num_slices, (n_gpu + 31u) / 32u);
                        if (cpu_v != 0u) {
                            [enc endEncoding];
                            enc = nil;
                            if (sync) [cmd encodeSignalEvent:cpu_share->ready_event() value:cpu_v];
                            cmd = next_cmd(cmd);
                            if (!prof_on) enc = [cmd computeCommandEncoder];
                        }

                        // 2. SRAM-Fused Forward + PPO Clipped Loss + Backward Mega-Kernel!
                        prof_switch(enc, cmd, "flash_ppo");
                        [enc setBuffer:sl.obs.buf                 offset:sl.obs.offset_bytes                 atIndex:0];
                        [enc setBuffer:sl.actions.buf             offset:sl.actions.offset_bytes             atIndex:1];
                        [enc setBuffer:sl.logprobs.buf            offset:sl.logprobs.offset_bytes            atIndex:2];
                        [enc setBuffer:sl.values.buf              offset:sl.values.offset_bytes              atIndex:3];
                        [enc setBuffer:adv_src.buf                offset:adv_src.offset_bytes                atIndex:4];
                        [enc setBuffer:ret_src.buf                offset:ret_src.offset_bytes                atIndex:5];
                        [enc setBuffer:sl.masks.buf               offset:sl.masks.offset_bytes               atIndex:6];
                        [enc setBuffer:perm_t.buf                 offset:perm_off                           atIndex:7];
                        [enc setBuffer:pnet.weights_f16_arena.buf offset:0                                  atIndex:8];
                        [enc setBuffer:pnet.weights_arena.buf     offset:0                                  atIndex:9];
                        [enc setBuffer:pnet.rms_mean.buf          offset:pnet.rms_mean.offset_bytes         atIndex:10];
                        [enc setBuffer:pnet.rms_inv_std.buf       offset:pnet.rms_inv_std.offset_bytes      atIndex:11];
                        [enc setBuffer:met_t.buf                  offset:metrics_off                        atIndex:12];
                        [enc setBuffer:pnet.t_dw_partials.buf     offset:pnet.t_dw_partials.offset_bytes    atIndex:13];
                        [enc setBytes:&fp_gpu length:sizeof(fp_gpu) atIndex:14];
                        [enc setBytes:&pp_gpu length:sizeof(pp_gpu) atIndex:15];
                        if (fp_gpu.num_slices > 0u) {
                            if (prof_on && !reported_flash_dispatch) {
                                std::printf("[profile] dispatch %s depth=%u obs_pad=%u threads=%u simd_width=%lu "
                                            "static_tg_bytes=%lu max_threads=%lu\n", flash_kernel, fp_gpu.loop_depth,
                                            obs_dim_pad, flash_threads, (unsigned long)pso_flash_ppo.threadExecutionWidth,
                                            (unsigned long)pso_flash_ppo.staticThreadgroupMemoryLength,
                                            (unsigned long)pso_flash_ppo.maxTotalThreadsPerThreadgroup);
                                reported_flash_dispatch = true;
                            }
                            dispatch_groups(enc, pso_flash_ppo, fp_gpu.num_slices, flash_threads);
                        }
                        if (cpu_v != 0u) {
                            [enc endEncoding];
                            enc = nil;
                            cpu_share->set_gpu_part(cpu_v, cmd, n_gpu);
                            cmd = next_cmd(cmd);
                            cmd_after_v = cpu_v;
                            if (!prof_on) enc = [cmd computeCommandEncoder];
                        }

                        // 3. Slice Reduction -> grads_arena + PpoMetricsBuf (plus the CPU's row when it took part),
                        // averaged over the samples this update trained
                        FlashPpoParams fp_red = fp_gpu;
                        fp_red.cpu_slices = (cpu_v != 0u) ? 1u : 0u;
                        PpoLossParams pp_red = pp;
                        pp_red.N = n_gpu + n_cpu;
                        const float beta1 = 0.9f, beta2 = 0.999f;
                        const float bc1_inv = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(adam_steps[pol]))));
                        const float bc2_inv = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(adam_steps[pol]))));
                        const AdamWParams ap{
                            padded_params, 128u, cur_lr, beta1, beta2, 1e-5f,
                            cfg.weight_decay, cfg.max_grad_norm, bc1_inv, bc2_inv
                        };
                        if (!prof_on) {
                            const uint32_t red_groups = std::min(128u, std::max(1u, (padded_params + 255u) / 256u));
                            [enc setBuffer:pnet.t_dw_partials.buf offset:pnet.t_dw_partials.offset_bytes atIndex:0];
                            [enc setBuffer:pnet.grads_arena.buf   offset:0                               atIndex:1];
                            [enc setBuffer:met_t.buf              offset:metrics_off                     atIndex:2];
                            [enc setBytes:&fp_red length:sizeof(fp_red) atIndex:3];
                            [enc setBytes:&pp_red length:sizeof(pp_red) atIndex:4];
                            if (cpu_v != 0u) [enc setBuffer:cpu_share->row_buffer() offset:0 atIndex:5];
                            else             [enc setBuffer:pnet.t_dw_partials.buf offset:pnet.t_dw_partials.offset_bytes atIndex:5];
                            [enc setBuffer:norm_partials.buf      offset:norm_partials.offset_bytes      atIndex:6];
                            dispatch_groups(enc, pso_flash_red_norm, red_groups, 256u);
                        } else {
                            prof_switch(enc, cmd, "flash_reduce");
                            [enc setBuffer:pnet.t_dw_partials.buf offset:pnet.t_dw_partials.offset_bytes atIndex:0];
                            [enc setBuffer:pnet.grads_arena.buf   offset:0                               atIndex:1];
                            [enc setBuffer:met_t.buf              offset:metrics_off                     atIndex:2];
                            [enc setBytes:&fp_red length:sizeof(fp_red) atIndex:3];
                            [enc setBytes:&pp_red length:sizeof(pp_red) atIndex:4];
                            if (cpu_v != 0u) [enc setBuffer:cpu_share->row_buffer() offset:0 atIndex:5];
                            else             [enc setBuffer:pnet.t_dw_partials.buf offset:pnet.t_dw_partials.offset_bytes atIndex:5];
                            dispatch_1d(enc, pso_flash_red, padded_params + 1u, 256u);

                            prof_switch(enc, cmd, "grad_norm");
                            [enc setBuffer:pnet.grads_arena.buf offset:0 atIndex:0];
                            [enc setBuffer:norm_partials.buf    offset:norm_partials.offset_bytes atIndex:1];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                            dispatch_groups(enc, pso_norm_p1, 128u, 256u);
                        }

                        prof_switch(enc, cmd, (cfg.opt == OptKind::Muon) ? "muon" : "adamw");
                        if (cfg.opt == OptKind::Muon) {
                            muon.encode(enc, ctx, pnet, norm_partials, met_t.buf, metrics_off,
                                        MuonStepArgs{cur_muon_lr, cfg.muon_momentum, ap});
                        } else {
                            encode_adamw_fp16_step(enc, pnet, ap, met_t, metrics_off);
                        }
                    }
                }
                if (use_rms) {
                    prof_switch(enc, cmd, "obs_rms");
                    pnet.encode_obs_rms_update(enc, sl.obs.buf, sl.obs.offset_bytes, T * B, true);
                }
                [enc endEncoding];
                continue;
            }

            const bool single_enc = pnet.can_single_enc_train() && (!apply_kl || ref_net.can_single_enc_train());
            const bool use_fused_heads = single_enc && pnet.fused_heads && pnet.can_fuse_heads() && !apply_kl;
            const bool can_flash_fwd_heads_outer =
                (std::getenv("MP_FLASH_FWD_HEADS") != nullptr) &&
                !prof_on && use_fused_heads && gpu_obs_f16 && !use_rms && (pnet.enc_in_pad == obs_dim_pad) &&
                !pnet.hl_gauss && !pnet.use_bf16 && pnet.fused_scan && pnet.can_fuse_fast_scan() &&
                (pnet.pso_mingru_flash_fwd_heads != nil) && (cfg.fused_gather || contiguous_mb) &&
                !has_cobs && !apply_kl && (!cfg.gae_recompute || pp.normalize_adv == 0u);

            if (contiguous_mb && !can_flash_fwd_heads_outer) {
                id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                [blit copyFromBuffer:sl.obs.buf sourceOffset:sl.obs.offset_bytes
                            toBuffer:pnet.t_obs.buf destinationOffset:pnet.t_obs.offset_bytes
                                size:static_cast<size_t>(N_mb) * slot_obs_cols * slot_obs_elem];
                if (has_cobs) {
                    [blit copyFromBuffer:sl.critic_obs.buf sourceOffset:sl.critic_obs.offset_bytes
                                toBuffer:pnet.t_c_obs.buf destinationOffset:pnet.t_c_obs.offset_bytes
                                    size:static_cast<size_t>(N_mb) * slot_cobs_cols * slot_obs_elem];
                }
                if (!pnet.is_mlp()) {
                    [blit copyFromBuffer:sl.h0_saved.buf sourceOffset:sl.h0_saved.offset_bytes
                                toBuffer:pnet.t_h0_all.buf destinationOffset:pnet.t_h0_all.offset_bytes
                                    size:pnet.t_h0_all.byte_size()];
                }
                [blit endEncoding];
            }

            const Tensor& u_actions  = contiguous_mb ? sl.actions    : mb_actions;
            const Tensor& u_logprobs = contiguous_mb ? sl.logprobs   : mb_logprobs;
            const Tensor& u_values   = contiguous_mb ? sl.values     : mb_values;
            const Tensor& u_dones    = contiguous_mb ? sl.dones      : mb_dones;
            // --gae-recompute writes each minibatch's advantages and returns into the minibatch buffers.
            const bool    own_adv    = !contiguous_mb || cfg.gae_recompute;
            const Tensor& u_adv      = own_adv ? mb_adv : sl.advantages;
            const Tensor& u_ret      = own_adv ? mb_ret : sl.returns;
            const Tensor& u_masks    = contiguous_mb ? sl.masks      : mb_masks;

            if (single_enc) {
                id<MTLComputeCommandEncoder> enc = prof_on ? nil : [cmd computeCommandEncoder];
                for (uint32_t e = 0; e < cfg.update_epochs; ++e) {
                    const size_t perm_off = perm_t.offset_bytes + (static_cast<size_t>(pol) * cfg.update_epochs + e) * B_train * sizeof(uint32_t);
                    for (uint32_t mbi = 0; mbi < cfg.num_minibatches; ++mbi) {
                        adam_steps[pol] += 1ULL;
                        const uint32_t m_idx = pol * total_updates_per_iter + e * cfg.num_minibatches + mbi;
                        const size_t metrics_off = met_t.offset_bytes + static_cast<size_t>(m_idx) * sizeof(PpoMetricsBuf);
                        const uint32_t spt        = std::max(1u, 64u / T);
                        const bool     direct_adv_perm = !cfg.gae_recompute && (pp.normalize_adv != 0u) &&
                                                         (can_flash_fwd_heads_outer || cpu_mingru_share != nullptr);
                        if (direct_adv_perm) {
                            FlashPpoParams fp_adv{};
                            fp_adv.T          = T;
                            fp_adv.B_total    = B;
                            fp_adv.MB         = MB;
                            fp_adv.mb_offset  = mbi * MB;
                            fp_adv.contiguous = contiguous_mb ? 1u : 0u;
                            prof_switch(enc, cmd, "adv_stats");
                            [enc setBuffer:sl.advantages.buf offset:sl.advantages.offset_bytes atIndex:0];
                            [enc setBuffer:perm_t.buf        offset:perm_off                   atIndex:1];
                            [enc setBuffer:adv_partials.buf  offset:adv_partials.offset_bytes  atIndex:2];
                            [enc setBytes:&fp_adv length:sizeof(fp_adv) atIndex:3];
                            dispatch_groups(enc, pso_adv_perm_p1, 64u, 256u);

                            [enc setBuffer:adv_partials.buf offset:adv_partials.offset_bytes atIndex:0];
                            [enc setBuffer:met_t.buf        offset:metrics_off               atIndex:1];
                            [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                            dispatch_groups(enc, pso_adv_p2, 1u, 64u);
                        }
                        const bool     lag_mb     = mg_lag && (pol == 0u) && (e == 0u) && (mbi == 0u);
                        const bool     can_mg_cpu = (cpu_mingru_share != nullptr) && (pol == 0u) && use_fused_heads &&
                                                    (!cfg.gae_recompute || pp.normalize_adv == 0u) && (!lag_mb || lag_defer_ok);
                        const uint32_t mb_split   = can_mg_cpu
                            ? cpu_mingru_share->gpu_sequences(MB, spt, lag_mb ? MinGruShareKind::Lag : MinGruShareKind::Sync)
                            : MB;
                        const uint32_t mb_gpu     = (lag_mb && mb_split == 0u && mg_lag_prev_mb == 0u) ? MB : mb_split;
                        const bool     sync_mg    = !lag_mb && (mb_gpu < MB);
                        const uint32_t mb_cpu     = sync_mg ? (MB - mb_gpu) : (lag_mb ? mg_lag_prev_mb : 0u);
                        const uint32_t n_gpu      = T * mb_gpu;
                        const uint32_t n_eff      = T * (mb_gpu + mb_cpu);
                        const uint64_t cpu_v      = sync_mg
                            ? cpu_mingru_share->submit(cpu_mingru_job(sl, perm_t, perm_off, met_t, metrics_off, pnet,
                                                                      cfg, pp, T, B, MB, mbi, mb_gpu, use_rms,
                                                                      cpu_mingru_share->row()),
                                                       MinGruShareKind::Sync)
                            : (lag_mb ? mg_lag_prev_v : 0u);
                        if (lag_mb && mb_gpu < MB) {
                            mg_lag_next          = cpu_mingru_job(sl, perm_t, perm_off, met_t, metrics_off, pnet,
                                                                  cfg, pp, T, B, MB, mbi, mb_gpu, use_rms,
                                                                  cpu_mingru_share->row());
                            mg_lag_next.vtrace_lag = cfg.vtrace_lag ? 1u : 0u;
                            mg_lag_next_perm     = (mg_lag_next.contiguous != 0u)
                                ? nullptr
                                : (mg_lag_next.perm + mg_lag_next.mb_offset);
                            mg_lag_next_perm_len = (mg_lag_next.contiguous != 0u) ? 0u : MB;
                            mg_lag_next_pending  = true;
                        }
                        pnet.active_train_mb = (mb_gpu < MB) ? mb_gpu : 0u;
                        pnet.active_eff_n    = n_eff;
                        if (cpu_v != 0u) {
                            if (enc) { [enc endEncoding]; enc = nil; }
                            if (sync_mg) [cmd encodeSignalEvent:cpu_mingru_share->ready_event() value:cpu_v];
                            cmd = next_cmd(cmd);
                            if (!prof_on) enc = [cmd computeCommandEncoder];
                        }

                        const bool can_flash_fwd_heads = can_flash_fwd_heads_outer && (mb_gpu > 0u);
                        if (can_flash_fwd_heads) {
                            const size_t mb_perm_off = perm_off + static_cast<size_t>(mbi) * MB * sizeof(uint32_t);
                            nets[pol].fused_zero_gather = {
                                sl.obs.buf,      sl.obs.offset_bytes,
                                sl.dones.buf,    sl.dones.offset_bytes,
                                sl.h0_saved.buf, sl.h0_saved.offset_bytes,
                                perm_t.buf,      mb_perm_off,
                                B,               contiguous_mb
                            };
                            PpoLossParams pp_eff = pp;
                            pp_eff.N = n_eff;
                            pnet.encode_flash_fwd_heads_ppo(
                                enc, sl.dones, sl.rewards, sl.h0_saved,
                                sl.actions, sl.logprobs, sl.values, sl.masks,
                                sl.advantages, sl.returns, met_t.buf, metrics_off, pp_eff,
                                cfg.gae_recompute, cfg.clamp_rewards, cfg.gamma, cfg.gae_lambda
                            );
                            pnet.encode_train_backward_in_enc(enc, cmd, sl.dones, true);
                            nets[pol].fused_zero_gather = {};
                        } else {
                            const GatherParams gp{T, B, mb_gpu, obs_dim, obs_dim_pad, H, L, mbi * MB, act_stride, use_rms ? 1u : 0u, O,
                                                  cfg.gae_recompute ? 1u : 0u};

                            if (!contiguous_mb) {
                                prof_switch(enc, cmd, "mb_gather");
                                if (!cfg.fused_gather) {
                                    [enc setBuffer:sl.obs.buf           offset:sl.obs.offset_bytes           atIndex:0];
                                    [enc setBuffer:perm_t.buf           offset:perm_off                      atIndex:1];
                                    [enc setBuffer:pnet.t_obs.buf       offset:pnet.t_obs.offset_bytes       atIndex:2];
                                    [enc setBuffer:pnet.rms_mean.buf    offset:pnet.rms_mean.offset_bytes    atIndex:3];
                                    [enc setBuffer:pnet.rms_inv_std.buf offset:pnet.rms_inv_std.offset_bytes atIndex:4];
                                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                                    uint32_t obs_threads = gpu_obs_f16 ? (n_gpu * (obs_dim_pad >> 2u)) : (n_gpu * obs_dim_pad);
                                    dispatch_1d(enc, pso_g_obs, obs_threads);
                                }
                                if (has_cobs) {
                                    const GatherParams cgp{T, B, mb_gpu, c_obs_dim, c_obs_pad, H, L, mbi * MB, act_stride, use_rms ? 1u : 0u, O, 0u};
                                    [enc setBuffer:sl.critic_obs.buf      offset:sl.critic_obs.offset_bytes      atIndex:0];
                                    [enc setBuffer:perm_t.buf             offset:perm_off                        atIndex:1];
                                    [enc setBuffer:pnet.t_c_obs.buf       offset:pnet.t_c_obs.offset_bytes       atIndex:2];
                                    [enc setBuffer:pnet.c_rms_mean.buf    offset:pnet.c_rms_mean.offset_bytes    atIndex:3];
                                    [enc setBuffer:pnet.c_rms_inv_std.buf offset:pnet.c_rms_inv_std.offset_bytes atIndex:4];
                                    [enc setBytes:&cgp length:sizeof(cgp) atIndex:5];
                                    uint32_t c_threads = gpu_obs_f16 ? (n_gpu * (c_obs_pad >> 2u)) : (n_gpu * c_obs_pad);
                                    dispatch_1d(enc, pso_g_obs, c_threads);
                                }
                                if (apply_kl) {
                                    const GatherParams rgp{T, B, mb_gpu, obs_dim, obs_dim_pad, H, L, mbi * MB, act_stride, ref_net.has_obs_rms ? 1u : 0u, O, 0u};
                                    [enc setBuffer:sl.obs.buf              offset:sl.obs.offset_bytes              atIndex:0];
                                    [enc setBuffer:perm_t.buf              offset:perm_off                         atIndex:1];
                                    [enc setBuffer:ref_net.t_obs.buf       offset:ref_net.t_obs.offset_bytes       atIndex:2];
                                    [enc setBuffer:ref_net.rms_mean.buf    offset:ref_net.rms_mean.offset_bytes    atIndex:3];
                                    [enc setBuffer:ref_net.rms_inv_std.buf offset:ref_net.rms_inv_std.offset_bytes atIndex:4];
                                    [enc setBytes:&rgp length:sizeof(rgp) atIndex:5];
                                    uint32_t obs_threads = gpu_obs_f16 ? (n_gpu * (obs_dim_pad >> 2u)) : (n_gpu * obs_dim_pad);
                                    dispatch_1d(enc, pso_g_obs, obs_threads);

                                    if (!ref_net.is_mlp()) {
                                        [enc setBuffer:sl.h0_saved.buf      offset:sl.h0_saved.offset_bytes      atIndex:0];
                                        [enc setBuffer:perm_t.buf           offset:perm_off                      atIndex:1];
                                        [enc setBuffer:ref_net.t_h0_all.buf offset:ref_net.t_h0_all.offset_bytes atIndex:2];
                                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                                        dispatch_1d(enc, pso_g_h0, L * mb_gpu * (H >> 2u));
                                    }
                                }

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
                                dispatch_1d(enc, pso_g_scal, n_gpu);

                                if (!pnet.is_mlp()) {
                                    [enc setBuffer:sl.h0_saved.buf   offset:sl.h0_saved.offset_bytes   atIndex:0];
                                    [enc setBuffer:perm_t.buf        offset:perm_off                   atIndex:1];
                                    [enc setBuffer:pnet.t_h0_all.buf offset:pnet.t_h0_all.offset_bytes atIndex:2];
                                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                                    dispatch_1d(enc, pso_g_h0, L * mb_gpu * (H >> 2u));
                                }

                                if (has_mask) {
                                    [enc setBuffer:sl.masks.buf offset:sl.masks.offset_bytes atIndex:0];
                                    [enc setBuffer:perm_t.buf   offset:perm_off              atIndex:1];
                                    [enc setBuffer:mb_masks.buf offset:mb_masks.offset_bytes atIndex:2];
                                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                                    dispatch_1d(enc, pso_g_masks, n_gpu * O);
                                }
                            }
                            if (!cfg.gae_recompute && !direct_adv_perm) encode_adv_stats(enc, u_adv, met_t, metrics_off, pp);

                            if (apply_kl) ref_net.encode_train_forward_in_enc(enc, cmd, u_dones, false);
                            const bool inline_gae = cfg.gae_recompute && !prof_on && use_fused_heads &&
                                                    pnet.fused_scan && pnet.can_fuse_fast_scan();
                            if (cfg.fused_gather && !contiguous_mb) {
                                const size_t mb_perm_off = perm_off + static_cast<size_t>(mbi) * MB * sizeof(uint32_t);
                                nets[pol].fused_obs_source = {sl.obs.buf, sl.obs.offset_bytes, perm_t.buf, mb_perm_off, B};
                            }
                            if (inline_gae) {
                                const size_t mb_perm_off = perm_off + static_cast<size_t>(mbi) * MB * sizeof(uint32_t);
                                nets[pol].fused_gae_source = {
                                    sl.rewards.buf, sl.rewards.offset_bytes,
                                    mb_adv.buf,     mb_adv.offset_bytes,
                                    mb_ret.buf,     mb_ret.offset_bytes,
                                    perm_t.buf,     mb_perm_off,
                                    B,              contiguous_mb, cfg.clamp_rewards, cfg.gamma, cfg.gae_lambda
                                };
                            }
                            pnet.encode_train_forward_in_enc(enc, cmd, u_dones, use_fused_heads);
                            nets[pol].fused_obs_source = {};
                            nets[pol].fused_gae_source = {};

                            if (cfg.gae_recompute) {
                                if (!inline_gae) {
                                    const GaeMbParams gmp{T, B, mb_gpu, mbi * MB, contiguous_mb ? 1u : 0u, cfg.clamp_rewards ? 1u : 0u,
                                                          cfg.gamma, cfg.gae_lambda};
                                    prof_switch(enc, cmd, "gae_mb");
                                    [enc setBuffer:sl.rewards.buf    offset:sl.rewards.offset_bytes    atIndex:0];
                                    [enc setBuffer:sl.dones.buf      offset:sl.dones.offset_bytes      atIndex:1];
                                    [enc setBuffer:perm_t.buf        offset:perm_off                   atIndex:2];
                                    [enc setBuffer:pnet.t_values.buf offset:pnet.t_values.offset_bytes atIndex:3];
                                    [enc setBuffer:mb_adv.buf        offset:mb_adv.offset_bytes        atIndex:4];
                                    [enc setBuffer:mb_ret.buf        offset:mb_ret.offset_bytes        atIndex:5];
                                    [enc setBytes:&gmp length:sizeof(gmp) atIndex:6];
                                    dispatch_1d(enc, pso_gae_mb, mb_gpu);
                                }
                                encode_adv_stats(enc, mb_adv, met_t, metrics_off, pp);
                            }

                            if (use_fused_heads) {
                                PpoLossParams pp_eff = pp;
                                pp_eff.N = n_eff;
                                prof_switch(enc, cmd, "heads_loss_bwd");
                                pnet.encode_fused_heads_ppo_loss_bwd(enc, u_actions, u_logprobs, u_values, u_adv, u_ret,
                                                                     u_masks, met_t.buf, metrics_off, pp_eff);
                            } else {
                                prof_switch(enc, cmd, "ppo_loss");
                                [enc setBuffer:pnet.t_logits.buf   offset:pnet.t_logits.offset_bytes   atIndex:0];
                                [enc setBuffer:pnet.t_values.buf   offset:pnet.t_values.offset_bytes   atIndex:1];
                                [enc setBuffer:u_actions.buf       offset:u_actions.offset_bytes       atIndex:2];
                                [enc setBuffer:u_logprobs.buf      offset:u_logprobs.offset_bytes      atIndex:3];
                                [enc setBuffer:u_values.buf        offset:u_values.offset_bytes        atIndex:4];
                                [enc setBuffer:u_adv.buf           offset:u_adv.offset_bytes           atIndex:5];
                                [enc setBuffer:u_ret.buf           offset:u_ret.offset_bytes           atIndex:6];
                                [enc setBuffer:met_t.buf           offset:metrics_off                  atIndex:7];
                                [enc setBuffer:pnet.t_d_logits.buf offset:pnet.t_d_logits.offset_bytes atIndex:8];
                                [enc setBuffer:pnet.t_d_values.buf offset:pnet.t_d_values.offset_bytes atIndex:9];
                                [enc setBuffer:ppo_partials.buf    offset:ppo_partials.offset_bytes    atIndex:10];
                                [enc setBuffer:pnet.log_std.buf    offset:pnet.log_std.offset_bytes    atIndex:11];
                                [enc setBytes:&pp length:sizeof(pp) atIndex:12];
                                [enc setBuffer:u_masks.buf         offset:u_masks.offset_bytes         atIndex:13];
                                [enc setBuffer:(apply_kl ? ref_net.t_logits.buf : pnet.t_logits.buf)
                                        offset:(apply_kl ? ref_net.t_logits.offset_bytes : pnet.t_logits.offset_bytes) atIndex:14];
                                [enc setBuffer:(apply_kl ? ref_net.log_std.buf : pnet.log_std.buf)
                                        offset:(apply_kl ? ref_net.log_std.offset_bytes : pnet.log_std.offset_bytes) atIndex:15];
                                dispatch_groups(enc, pso_ppo_p1, 128u, 256u);

                                [enc setBuffer:ppo_partials.buf   offset:ppo_partials.offset_bytes   atIndex:0];
                                [enc setBuffer:met_t.buf          offset:metrics_off                 atIndex:1];
                                [enc setBuffer:pnet.d_log_std.buf offset:pnet.d_log_std.offset_bytes atIndex:2];
                                [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                                dispatch_groups(enc, pso_ppo_fin, 1u, 128u);
                            }

                            pnet.encode_train_backward_in_enc(enc, cmd, u_dones, use_fused_heads);
                        }
                        pnet.active_train_mb = 0u;
                        pnet.active_eff_n    = 0u;

                        const float beta1 = 0.9f, beta2 = 0.999f;
                        const float bc1_inv = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(adam_steps[pol]))));
                        const float bc2_inv = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(adam_steps[pol]))));
                        const AdamWParams ap{
                            padded_params, 128u, cur_lr, beta1, beta2, 1e-5f,
                            cfg.weight_decay, cfg.max_grad_norm, bc1_inv, bc2_inv
                        };

                        if (cpu_v != 0u) {
                            if (enc) { [enc endEncoding]; enc = nil; }
                            cpu_mingru_share->set_gpu_part(cpu_v, cmd, mb_gpu);
                            cmd = next_cmd(cmd);
                            cmd_after_v = cpu_v;
                            if (!prof_on) enc = [cmd computeCommandEncoder];

                            const CpuGradAddParams cgp{padded_params, 1.0f / static_cast<float>(n_eff)};
                            if (!prof_on) {
                                [enc setBuffer:pnet.grads_arena.buf           offset:0                          atIndex:0];
                                [enc setBuffer:cpu_mingru_share->row_buffer() offset:0                          atIndex:1];
                                [enc setBuffer:met_t.buf                      offset:metrics_off                atIndex:2];
                                [enc setBuffer:norm_partials.buf              offset:norm_partials.offset_bytes atIndex:3];
                                [enc setBytes:&cgp length:sizeof(cgp) atIndex:4];
                                dispatch_groups(enc, pso_cpu_grad_add_norm, 128u, 256u);
                            } else {
                                prof_switch(enc, cmd, "cpu_grad_add");
                                [enc setBuffer:pnet.grads_arena.buf           offset:0           atIndex:0];
                                [enc setBuffer:cpu_mingru_share->row_buffer() offset:0           atIndex:1];
                                [enc setBuffer:met_t.buf                      offset:metrics_off atIndex:2];
                                [enc setBytes:&cgp length:sizeof(cgp) atIndex:3];
                                dispatch_1d(enc, pso_cpu_grad_add, padded_params + 1u, 256u);

                                prof_switch(enc, cmd, "grad_norm");
                                [enc setBuffer:pnet.grads_arena.buf offset:0 atIndex:0];
                                [enc setBuffer:norm_partials.buf    offset:norm_partials.offset_bytes atIndex:1];
                                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                                dispatch_groups(enc, pso_norm_p1, 128u, 256u);
                            }
                        } else {
                            prof_switch(enc, cmd, "grad_norm");
                            [enc setBuffer:pnet.grads_arena.buf offset:0 atIndex:0];
                            [enc setBuffer:norm_partials.buf    offset:norm_partials.offset_bytes atIndex:1];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                            dispatch_groups(enc, pso_norm_p1, 128u, 256u);
                        }

                        prof_switch(enc, cmd, (cfg.opt == OptKind::Muon) ? "muon" : "adamw");
                        if (cfg.opt == OptKind::Muon) {
                            muon.encode(enc, ctx, pnet, norm_partials, met_t.buf, metrics_off,
                                        MuonStepArgs{cur_muon_lr, cfg.muon_momentum, ap});
                        } else {
                            encode_adamw_fp16_step(enc, pnet, ap, met_t, metrics_off);
                        }
                    }
                }
                if (use_rms) {
                    prof_switch(enc, cmd, "obs_rms");
                    pnet.encode_obs_rms_update(enc, sl.obs.buf, sl.obs.offset_bytes, T * B, gpu_obs_f16);
                    if (has_cobs) {
                        pnet.encode_c_obs_rms_update(enc, sl.critic_obs.buf, sl.critic_obs.offset_bytes, T * B, gpu_obs_f16);
                    }
                }
                if (enc) [enc endEncoding];
                continue;
            }

            for (uint32_t e = 0; e < cfg.update_epochs; ++e) {
                const size_t perm_off = perm_t.offset_bytes + (static_cast<size_t>(pol) * cfg.update_epochs + e) * B_train * sizeof(uint32_t);
                for (uint32_t mbi = 0; mbi < cfg.num_minibatches; ++mbi) {
                    adam_steps[pol] += 1ULL;
                    const uint32_t m_idx = pol * total_updates_per_iter + e * cfg.num_minibatches + mbi;
                    const size_t metrics_off = met_t.offset_bytes + static_cast<size_t>(m_idx) * sizeof(PpoMetricsBuf);
                    const GatherParams gp{T, B, MB, obs_dim, obs_dim_pad, H, L, mbi * MB, act_stride, use_rms ? 1u : 0u, O,
                                          cfg.gae_recompute ? 1u : 0u};

                    {
                        id<MTLComputeCommandEncoder> enc = prof_on ? kprof.encoder(cmd, "mb_gather") : [cmd computeCommandEncoder];
                        if (!contiguous_mb) {
                            [enc setBuffer:sl.obs.buf           offset:sl.obs.offset_bytes           atIndex:0];
                            [enc setBuffer:perm_t.buf           offset:perm_off                      atIndex:1];
                            [enc setBuffer:pnet.t_obs.buf       offset:pnet.t_obs.offset_bytes       atIndex:2];
                            [enc setBuffer:pnet.rms_mean.buf    offset:pnet.rms_mean.offset_bytes    atIndex:3];
                            [enc setBuffer:pnet.rms_inv_std.buf offset:pnet.rms_inv_std.offset_bytes atIndex:4];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                            uint32_t obs_threads = gpu_obs_f16 ? (N_mb * (obs_dim_pad >> 2u)) : (N_mb * obs_dim_pad);
                            // --fused-gather: the fused forward below reads the rollout's observations itself.
                            if (!cfg.fused_gather) dispatch_1d(enc, pso_g_obs, obs_threads);

                            if (has_cobs) {
                                const GatherParams cgp{T, B, MB, c_obs_dim, c_obs_pad, H, L, mbi * MB, act_stride, use_rms ? 1u : 0u, O, 0u};
                                [enc setBuffer:sl.critic_obs.buf      offset:sl.critic_obs.offset_bytes      atIndex:0];
                                [enc setBuffer:perm_t.buf             offset:perm_off                        atIndex:1];
                                [enc setBuffer:pnet.t_c_obs.buf       offset:pnet.t_c_obs.offset_bytes       atIndex:2];
                                [enc setBuffer:pnet.c_rms_mean.buf    offset:pnet.c_rms_mean.offset_bytes    atIndex:3];
                                [enc setBuffer:pnet.c_rms_inv_std.buf offset:pnet.c_rms_inv_std.offset_bytes atIndex:4];
                                [enc setBytes:&cgp length:sizeof(cgp) atIndex:5];
                                uint32_t c_threads = gpu_obs_f16 ? (N_mb * (c_obs_pad >> 2u)) : (N_mb * c_obs_pad);
                                dispatch_1d(enc, pso_g_obs, c_threads);
                            }

                            if (apply_kl) {
                                const GatherParams rgp{T, B, MB, obs_dim, obs_dim_pad, H, L, mbi * MB, act_stride, ref_net.has_obs_rms ? 1u : 0u, O, 0u};
                                [enc setBuffer:sl.obs.buf              offset:sl.obs.offset_bytes              atIndex:0];
                                [enc setBuffer:perm_t.buf              offset:perm_off                         atIndex:1];
                                [enc setBuffer:ref_net.t_obs.buf       offset:ref_net.t_obs.offset_bytes       atIndex:2];
                                [enc setBuffer:ref_net.rms_mean.buf    offset:ref_net.rms_mean.offset_bytes    atIndex:3];
                                [enc setBuffer:ref_net.rms_inv_std.buf offset:ref_net.rms_inv_std.offset_bytes atIndex:4];
                                [enc setBytes:&rgp length:sizeof(rgp) atIndex:5];
                                dispatch_1d(enc, pso_g_obs, obs_threads);

                                if (!ref_net.is_mlp()) {
                                    [enc setBuffer:sl.h0_saved.buf      offset:sl.h0_saved.offset_bytes      atIndex:0];
                                    [enc setBuffer:perm_t.buf           offset:perm_off                      atIndex:1];
                                    [enc setBuffer:ref_net.t_h0_all.buf offset:ref_net.t_h0_all.offset_bytes atIndex:2];
                                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                                    dispatch_1d(enc, pso_g_h0, use_fp16 ? (L * MB * (H >> 2u)) : (L * MB * H));
                                }
                            }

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

                            if (!pnet.is_mlp()) {
                                [enc setBuffer:sl.h0_saved.buf   offset:sl.h0_saved.offset_bytes   atIndex:0];
                                [enc setBuffer:perm_t.buf        offset:perm_off                   atIndex:1];
                                [enc setBuffer:pnet.t_h0_all.buf offset:pnet.t_h0_all.offset_bytes atIndex:2];
                                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                                dispatch_1d(enc, pso_g_h0, use_fp16 ? (L * MB * (H >> 2u)) : (L * MB * H));
                            }

                            if (has_mask) {
                                [enc setBuffer:sl.masks.buf offset:sl.masks.offset_bytes atIndex:0];
                                [enc setBuffer:perm_t.buf   offset:perm_off              atIndex:1];
                                [enc setBuffer:mb_masks.buf offset:mb_masks.offset_bytes atIndex:2];
                                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                                dispatch_1d(enc, pso_g_masks, N_mb * O);
                            }
                        }

                        if (!cfg.gae_recompute) encode_adv_stats(enc, u_adv, met_t, metrics_off, pp);
                        [enc endEncoding];
                    }

                    if (apply_kl) ref_net.encode_train_forward(cmd, u_dones);
                    if (cfg.fused_gather && !contiguous_mb) {
                        const size_t mb_perm_off = perm_off + static_cast<size_t>(mbi) * MB * sizeof(uint32_t);
                        nets[pol].fused_obs_source = {sl.obs.buf, sl.obs.offset_bytes, perm_t.buf, mb_perm_off, B};
                    }
                    pnet.encode_train_forward(cmd, u_dones);
                    nets[pol].fused_obs_source = {};

                    if (cfg.gae_recompute) {
                        const GaeMbParams gmp{T, B, MB, mbi * MB, contiguous_mb ? 1u : 0u, cfg.clamp_rewards ? 1u : 0u,
                                              cfg.gamma, cfg.gae_lambda};
                        id<MTLComputeCommandEncoder> enc = prof_on ? kprof.encoder(cmd, "gae_mb") : [cmd computeCommandEncoder];
                        [enc setBuffer:sl.rewards.buf    offset:sl.rewards.offset_bytes    atIndex:0];
                        [enc setBuffer:sl.dones.buf      offset:sl.dones.offset_bytes      atIndex:1];
                        [enc setBuffer:perm_t.buf        offset:perm_off                   atIndex:2];
                        [enc setBuffer:pnet.t_values.buf offset:pnet.t_values.offset_bytes atIndex:3];
                        [enc setBuffer:mb_adv.buf        offset:mb_adv.offset_bytes        atIndex:4];
                        [enc setBuffer:mb_ret.buf        offset:mb_ret.offset_bytes        atIndex:5];
                        [enc setBytes:&gmp length:sizeof(gmp) atIndex:6];
                        dispatch_1d(enc, pso_gae_mb, MB);
                        encode_adv_stats(enc, mb_adv, met_t, metrics_off, pp);
                        [enc endEncoding];
                    }

                    {
                        id<MTLComputeCommandEncoder> enc = prof_on ? kprof.encoder(cmd, "ppo_loss") : [cmd computeCommandEncoder];
                        [enc setBuffer:pnet.t_logits.buf   offset:pnet.t_logits.offset_bytes   atIndex:0];
                        [enc setBuffer:pnet.t_values.buf   offset:pnet.t_values.offset_bytes   atIndex:1];
                        [enc setBuffer:u_actions.buf       offset:u_actions.offset_bytes       atIndex:2];
                        [enc setBuffer:u_logprobs.buf      offset:u_logprobs.offset_bytes      atIndex:3];
                        [enc setBuffer:u_values.buf        offset:u_values.offset_bytes        atIndex:4];
                        [enc setBuffer:u_adv.buf           offset:u_adv.offset_bytes           atIndex:5];
                        [enc setBuffer:u_ret.buf           offset:u_ret.offset_bytes           atIndex:6];
                        [enc setBuffer:met_t.buf           offset:metrics_off                  atIndex:7];
                        [enc setBuffer:pnet.t_d_logits.buf offset:pnet.t_d_logits.offset_bytes atIndex:8];
                        [enc setBuffer:pnet.t_d_values.buf offset:pnet.t_d_values.offset_bytes atIndex:9];
                        [enc setBuffer:ppo_partials.buf    offset:ppo_partials.offset_bytes    atIndex:10];
                        [enc setBuffer:pnet.log_std.buf    offset:pnet.log_std.offset_bytes    atIndex:11];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:12];
                        [enc setBuffer:u_masks.buf         offset:u_masks.offset_bytes         atIndex:13];
                        [enc setBuffer:(apply_kl ? ref_net.t_logits.buf : pnet.t_logits.buf)
                                offset:(apply_kl ? ref_net.t_logits.offset_bytes : pnet.t_logits.offset_bytes) atIndex:14];
                        [enc setBuffer:(apply_kl ? ref_net.log_std.buf : pnet.log_std.buf)
                                offset:(apply_kl ? ref_net.log_std.offset_bytes : pnet.log_std.offset_bytes) atIndex:15];
                        dispatch_groups(enc, pso_ppo_p1, 128u, 256u);

                        [enc setBuffer:ppo_partials.buf   offset:ppo_partials.offset_bytes   atIndex:0];
                        [enc setBuffer:met_t.buf          offset:metrics_off                 atIndex:1];
                        [enc setBuffer:pnet.d_log_std.buf offset:pnet.d_log_std.offset_bytes atIndex:2];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                        dispatch_groups(enc, pso_ppo_fin, 1u, 128u);
                        [enc endEncoding];
                    }

                    pnet.encode_train_backward(cmd, u_dones);

                    {
                        const float beta1 = 0.9f, beta2 = 0.999f;
                        const float bc1_inv = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(adam_steps[pol]))));
                        const float bc2_inv = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(adam_steps[pol]))));
                        const AdamWParams ap{
                            padded_params, 128u, cur_lr, beta1, beta2, 1e-5f,
                            cfg.weight_decay, cfg.max_grad_norm, bc1_inv, bc2_inv
                        };
                        id<MTLComputeCommandEncoder> enc = prof_on ? kprof.encoder(cmd, "grad_norm") : [cmd computeCommandEncoder];
                        [enc setBuffer:pnet.grads_arena.buf offset:0 atIndex:0];
                        [enc setBuffer:norm_partials.buf    offset:norm_partials.offset_bytes atIndex:1];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                        dispatch_groups(enc, pso_norm_p1, 128u, 256u);

                        prof_switch(enc, cmd, (cfg.opt == OptKind::Muon) ? "muon" : "adamw");
                        if (cfg.opt == OptKind::Muon) {
                            muon.encode(enc, ctx, pnet, norm_partials, met_t.buf, metrics_off,
                                        MuonStepArgs{cur_muon_lr, cfg.muon_momentum, ap});
                        } else if (use_fp16) {
                            encode_adamw_fp16_step(enc, pnet, ap, met_t, metrics_off);
                        } else {
                            [enc setBuffer:pnet.weights_arena.buf offset:0 atIndex:0];
                            [enc setBuffer:pnet.grads_arena.buf   offset:0 atIndex:1];
                            [enc setBuffer:pnet.opt_m_arena.buf   offset:0 atIndex:2];
                            [enc setBuffer:pnet.opt_v_arena.buf   offset:0 atIndex:3];
                            [enc setBuffer:norm_partials.buf      offset:norm_partials.offset_bytes atIndex:4];
                            [enc setBuffer:met_t.buf              offset:metrics_off atIndex:5];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                            dispatch_1d(enc, pso_adamw, padded_params, 256u);
                        }
                        [enc endEncoding];
                    }
                }
            }

            if (use_rms) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                pnet.encode_obs_rms_update(enc, sl.obs.buf, sl.obs.offset_bytes, T * B, gpu_obs_f16);
                if (has_cobs) {
                    pnet.encode_c_obs_rms_update(enc, sl.critic_obs.buf, sl.critic_obs.offset_bytes, T * B, gpu_obs_f16);
                }
                [enc endEncoding];
            }
        }
    };

    // 4. Episode & Custom Telemetry Rolling Window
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

    struct IterBatchStats { uint32_t eps = 0; double win_sum = 0.0; };
    // ring_end: the ring's write index captured on the GPU at the end of the finished iteration (pipelined
    // self-play), so only that iteration's episodes count; null reads the live index.
    auto drain_episode_stats = [&](const uint32_t* ring_end) -> IterBatchStats {
        IterBatchStats bs{};
        EpisodeStatsBuf* sb = stats_tensor.ptr<EpisodeStatsBuf>();
        uint32_t cur = ring_end ? *ring_end : __atomic_load_n(&sb->write_idx, __ATOMIC_RELAXED);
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
    LiveView live_view;
    if (cfg.live_render && cfg.backend == BackendType::GPU) {
        live_view.open(ctx, espec, B);
    }

    RuntimeMetrics m{};
    m.device_name        = ctx.device_name;
    m.env_name           = espec.name;
    m.backend_name       = std::string((cfg.backend == BackendType::GPU) ? "gpu" : "cpu")
                         + (net.is_mlp() ? "-mlp" : "")
                         + (self_play ? "-sp" : (multi_pol ? ("-p" + std::to_string(num_pols)) : (cfg.async_mode ? "-async" : "")))
                         + (net.use_bf16 ? "-bf16" : (use_fp16 ? "-fp16" : "-fp32"));
    m.num_envs           = B;
    m.hidden_size        = H;
    m.total_params       = net.logical_param_count() * num_pols;
    double net_mb = 0.0;
    for (uint32_t p = 0; p < num_pols; ++p) net_mb += nets[p].total_arena_mb();
    m.uma_mb             = net_mb + (self_play ? opp_nets[0].total_arena_mb() * (sp_pipelined ? 2.0 : 1.0) : 0.0) + (use_kl_ref ? ref_net.total_arena_mb() : 0.0)
                         + gpu_rollout_arena.mb() + shared_io_arena.mb();
    m.target_steps       = cfg.total_steps;
    m.total_iterations   = total_iters;
    m.num_custom_metrics = num_cm;
    for (uint32_t c = 0; c < num_cm; ++c) m.custom_metric_names[c] = espec.custom_metric_names[c];
    m.self_play_active   = self_play;
    m.elo                = 1000.0f;
    m.sp_pool_count      = self_play ? sp_pool.count : 0u;
    m.curriculum_active  = use_curr;
    m.difficulty         = cur_difficulty;
    m.num_policies       = num_pols;
    m.has_critic_obs     = has_cobs;
    m.dist_active        = dist.enabled;
    m.dist_is_pbt        = dist.is_pbt;
    m.dist_rank          = dist.rank;
    m.dist_world         = dist.world;
    m.cluster_sps        = 0.0;
    m.dist_sync_ms       = 0.0;
    m.dist_exploits      = 0;

    Env0Snapshot env0{};
    const double t_global_start = now_sec();

    if (cfg.async_mode) {
        @autoreleasepool {
            if (cfg.backend == BackendType::GPU) {
                id<MTLCommandBuffer> cmdR = [ctx.queue commandBufferWithUnretainedReferences];
                encode_gpu_rollout(cmdR, 0u, 0u, 0u, false);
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

    double ema_rollout_ms = 0.0, ema_gae_ms = 0.0, ema_train_ms = 0.0, ema_sync_ms = 0.0;
    bool ema_init = false;
    float adapt_lr = cur_lr_base;
    float best_score = -1e30f;
    uint32_t best_save_cd = 0u;
    uint32_t best_save_count = 0u;
    FILE* log_fp = nullptr;
    if (!cfg.log_path.empty()) {
        log_fp = std::fopen(cfg.log_path.c_str(), "wb");
        if (!log_fp) {
            std::fprintf(stderr, "[metalpuffer] WARNING: cannot open --log file '%s' for writing\n", cfg.log_path.c_str());
        }
    }

    auto compute_iter_lr = [&](uint32_t it) -> float {
        if (cfg.target_kl > 0.0f || (dist.enabled && dist.is_pbt)) return adapt_lr;
        return cfg.anneal_lr ? scheduled_lr(cur_lr_base, cfg.lr_schedule, cfg.min_lr_ratio, it, total_iters)
                             : cur_lr_base;
    };
    // Muon's rate follows the same schedule from its own base.
    auto compute_iter_muon_lr = [&](uint32_t it) -> float {
        return cfg.anneal_lr ? scheduled_lr(cfg.muon_lr, cfg.lr_schedule, cfg.min_lr_ratio, it, total_iters)
                             : cfg.muon_lr;
    };

    auto run_dist_sync = [&](uint32_t completed_it, bool is_last) {
        if (!dist.enabled) return;
        const bool due = (((completed_it + 1u) % dist.sync_every) == 0u) || is_last;
        if (!due) return;
        float local_sps_now = static_cast<float>(m.total_sps);
        float score_now = (use_curr && curr_metric_idx >= 0) ? m.custom_metric_vals[curr_metric_idx] : m.ep_return;
        DistSyncResult dr{};
        if (dist.is_pbt) {
            dr = dist.pbt_step(nets, ctx, completed_it + 1u, score_now, local_sps_now, adapt_lr, cur_ent_coef, cur_clip_coef);
            if (!dr.ok) {
                if (!cfg.quiet) std::printf("[metalpuffer-dist] rank %u: coordinator finished, continuing locally\n", dist.rank);
                dist.close();
                return;
            }
            if (dr.exploited) {
                adapt_lr      = dr.new_lr;
                cur_lr_base   = dr.new_lr;
                cur_ent_coef  = dr.new_ent;
                cur_clip_coef = dr.new_clip;
            }
        } else {
            dr = dist.sync_step(nets, ctx, completed_it + 1u, local_sps_now, m.ep_return);
            if (!dr.ok) {
                std::fprintf(stderr, "[metalpuffer-dist] ERROR: rank %u lost peer during sync at iter %u\n",
                             dist.rank, completed_it + 1u);
                dist.close();
                return;
            }
        }
        m.cluster_sps   = dr.cluster_sps;
        m.dist_sync_ms  = dr.sync_ms;
        m.dist_exploits = dist.exploit_count;
    };

    // Pipelined self-play: at the end of each iteration the GPU copies the episode ring's write index and, on
    // snapshot iterations, the learner's weights (the next iteration's update may already be running when the
    // CPU reads them). Two copies each, by iteration parity.
    id<MTLBuffer> sp_ring_end = nil;
    id<MTLBuffer> sp_snap_w[2]   = {nil, nil};
    id<MTLBuffer> sp_snap_rms[2] = {nil, nil};
    if (sp_pipelined) {
        sp_ring_end = [ctx.device newBufferWithLength:2u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!sp_pool.gpu_pool) {
            for (uint32_t k = 0; k < 2u; ++k) {
                sp_snap_w[k]   = [ctx.device newBufferWithLength:net.weights_arena.total_bytes options:MTLResourceStorageModeShared];
                sp_snap_rms[k] = [ctx.device newBufferWithLength:2u * obs_dim * sizeof(float) options:MTLResourceStorageModeShared];
            }
        }
    }
    auto sp_snapshot_due = [&](uint32_t it) -> bool {
        return ((it + 1u) % std::max(1u, cfg.sp_snapshot_every)) == 0u;
    };
    auto encode_sp_tail = [&](id<MTLCommandBuffer> cmd, uint32_t it) {
        const uint32_t k = it & 1u;
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit copyFromBuffer:stats_tensor.buf sourceOffset:stats_tensor.offset_bytes + offsetof(EpisodeStatsBuf, write_idx)
                    toBuffer:sp_ring_end destinationOffset:k * sizeof(uint32_t) size:sizeof(uint32_t)];
        if (sp_snapshot_due(it)) {
            if (sp_pool.gpu_pool) {
                sp_pool.encode_gpu_copy(blit, net, sp_pool.stage_phys[k], obs_dim);
            } else {
                [blit copyFromBuffer:net.weights_arena.buf sourceOffset:0
                            toBuffer:sp_snap_w[k] destinationOffset:0 size:net.weights_arena.total_bytes];
                if (net.has_obs_rms) {
                    const size_t rb = static_cast<size_t>(obs_dim) * sizeof(float);
                    [blit copyFromBuffer:net.rms_mean.buf    sourceOffset:net.rms_mean.offset_bytes    toBuffer:sp_snap_rms[k] destinationOffset:0  size:rb];
                    [blit copyFromBuffer:net.rms_inv_std.buf sourceOffset:net.rms_inv_std.offset_bytes toBuffer:sp_snap_rms[k] destinationOffset:rb size:rb];
                }
            }
        }
        [blit endEncoding];
    };

    auto finish_iter_metrics = [&](uint32_t finished_it, uint32_t buf_idx, float lr_used, int32_t opp_id_used,
                                   double r_ms, double g_ms, double t_ms, double s_ms, bool is_last,
                                   id<MTLCommandBuffer> inflight_cmd) {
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
        const uint32_t all_u = num_pols * total_updates_per_iter;
        for (uint32_t k = 0; k < all_u; ++k) {
            if (!std::isfinite(mb_m[k].pg_loss) || !std::isfinite(mb_m[k].vf_loss) || !std::isfinite(mb_m[k].grad_norm)) {
                nan_seen = true;
            }
            if (k < total_updates_per_iter) {
                pg_sum += mb_m[k].pg_loss; vf_sum += mb_m[k].vf_loss; ent_sum += mb_m[k].ent_loss;
                kl_sum += mb_m[k].approx_kl; cf_sum += mb_m[k].clipfrac; gn_sum += mb_m[k].grad_norm;
            }
        }
        const double inv_u = 1.0 / static_cast<double>(total_updates_per_iter);
        const uint32_t* ring_end = sp_pipelined ? (static_cast<const uint32_t*>(sp_ring_end.contents) + (finished_it & 1u)) : nullptr;
        IterBatchStats bs = drain_episode_stats(ring_end);

        if (self_play && opp_id_used >= 0) {
            if (bs.eps > 0u) sp_pool.record_batch_result(static_cast<uint32_t>(opp_id_used), bs.win_sum / static_cast<double>(bs.eps), bs.eps);
            if (sp_snapshot_due(finished_it)) {
                if (sp_pool.gpu_pool) {
                    sp_pool.commit_gpu_stage(finished_it & 1u, net.has_obs_rms, finished_it + 1u);
                } else if (sp_pipelined) {
                    const uint32_t k = finished_it & 1u;
                    const float* rms = static_cast<const float*>(sp_snap_rms[k].contents);
                    sp_pool.snapshot_from(sp_snap_w[k].contents, net.has_obs_rms ? rms : nullptr,
                                          net.has_obs_rms ? (rms + obs_dim) : nullptr, finished_it + 1u);
                } else {
                    sp_pool.snapshot(net, finished_it + 1u);
                }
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
        m.trained_sps    = (m.elapsed_sec > 1e-6)
            ? (static_cast<double>(static_cast<uint64_t>(finished_it + 1u) * trained_steps_per_iter) / m.elapsed_sec)
            : 0.0;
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

        // Auto-Curriculum update driven by target metric
        if (use_curr && ep_ring_count >= 64 && finished_it >= curr_cooldown_iter && cur_difficulty < 1.0f) {
            float tracked = (curr_metric_idx >= 0) ? m.custom_metric_vals[curr_metric_idx] : m.ep_return;
            if (tracked >= cfg.curr_target) {
                cur_difficulty = std::min(1.0f, cur_difficulty + cfg.curr_step);
                curr_cooldown_iter = finished_it + 4u;
            }
        }
        m.difficulty  = cur_difficulty;

        m.policy_loss = static_cast<float>(pg_sum * inv_u);
        m.value_loss  = static_cast<float>(vf_sum * inv_u);
        m.entropy     = static_cast<float>(ent_sum * inv_u);
        m.approx_kl   = static_cast<float>(kl_sum * inv_u);
        m.clipfrac    = static_cast<float>(cf_sum * inv_u);
        m.grad_norm   = static_cast<float>(gn_sum * inv_u);
        m.lr          = lr_used;
        if (nan_seen) m.had_nan = true;

        // IsaacGym / rsl_rl-style Adaptive-KL Learning Rate controller
        if (cfg.target_kl > 0.0f && std::isfinite(m.approx_kl)) {
            const float lr_min = std::max(1e-5f, cfg.lr * 0.05f);
            const float lr_max = std::min(1e-2f, cfg.lr * 5.0f);
            if (m.approx_kl > cfg.target_kl * 2.0f) {
                adapt_lr = std::max(lr_min, adapt_lr / 1.5f);
            } else if (m.approx_kl < cfg.target_kl * 0.5f && m.approx_kl > 1e-6f) {
                adapt_lr = std::min(lr_max, adapt_lr * 1.5f);
            }
        }

        // Race-free Auto-Save Best Checkpoint
        if (!cfg.save_best_path.empty() && !m.had_nan && ep_ring_count >= 32 &&
            finished_it >= 4u && finished_it >= best_save_cd &&
            (!use_curr || cur_difficulty >= 0.999f)) {
            float score = (use_curr && curr_metric_idx >= 0) ? m.custom_metric_vals[curr_metric_idx] : m.ep_return;
            if (score > best_score + 1e-4f) {
                if (inflight_cmd) {
                    wait_share_committed(inflight_after_v);
                    [inflight_cmd waitUntilCompleted];
                }
                bool saved_ok = true;
                for (uint32_t p = 0; p < num_pols; ++p) {
                    std::string bpath = (p == 0u) ? cfg.save_best_path : (cfg.save_best_path + ".p" + std::to_string(p));
                    if (!nets[p].save_checkpoint(bpath)) saved_ok = false;
                }
                if (saved_ok) {
                    best_score = score;
                    best_save_cd = finished_it + 4u;
                    best_save_count++;
                }
            }
        }

        // Zero-allocation structured JSONL logging
        if (log_fp) {
            char jbuf[2048];  // %.9g and %.17g: every float and double reads back bit for bit
            int pos = std::snprintf(
                jbuf, sizeof(jbuf),
                "{\"iter\":%u,\"steps\":%llu,\"elapsed_s\":%.17g,\"sps\":%.17g,\"trained_sps\":%.17g,"
                "\"rollout_ms\":%.17g,\"gae_ms\":%.17g,\"train_ms\":%.17g,\"sync_ms\":%.17g,"
                "\"ep_return\":%.9g,\"ep_len\":%.9g,\"pg_loss\":%.9g,\"vf_loss\":%.9g,"
                "\"entropy\":%.9g,\"kl\":%.9g,\"clipfrac\":%.9g,\"grad_norm\":%.9g,"
                "\"lr\":%.9g,\"difficulty\":%.9g",
                m.iteration, static_cast<unsigned long long>(m.total_steps),
                m.elapsed_sec, m.total_sps, m.trained_sps,
                m.rollout_ms, m.gae_ms, m.train_ms, m.sync_ms,
                m.ep_return, m.ep_length, m.policy_loss, m.value_loss,
                m.entropy, m.approx_kl, m.clipfrac, m.grad_norm,
                m.lr, m.difficulty);
            if (self_play && pos > 0 && static_cast<size_t>(pos) < sizeof(jbuf) - 64u) {
                pos += std::snprintf(jbuf + pos, sizeof(jbuf) - static_cast<size_t>(pos), ",\"elo\":%.9g", m.elo);
            }
            if (dist.enabled && pos > 0 && static_cast<size_t>(pos) < sizeof(jbuf) - 128u) {
                pos += std::snprintf(jbuf + pos, sizeof(jbuf) - static_cast<size_t>(pos),
                                     ",\"rank\":%u,\"cluster_sps\":%.17g,\"dist_sync_ms\":%.17g",
                                     m.dist_rank, m.cluster_sps, m.dist_sync_ms);
            }
            for (uint32_t c = 0; c < num_cm && pos > 0 && static_cast<size_t>(pos) < sizeof(jbuf) - 64u; ++c) {
                pos += std::snprintf(jbuf + pos, sizeof(jbuf) - static_cast<size_t>(pos),
                                     ",\"%s\":%.9g", m.custom_metric_names[c].c_str(), m.custom_metric_vals[c]);
            }
            if (pos > 0 && static_cast<size_t>(pos) < sizeof(jbuf) - 4u) {
                jbuf[pos++] = '}';
                jbuf[pos++] = '\n';
                std::fwrite(jbuf, 1, static_cast<size_t>(pos), log_fp);
                if (is_last || ((m.iteration & 15u) == 0u)) std::fflush(log_fp);
            }
        }

        if (ep_ring_count >= 16 && m.ep_return > result.peak_ep_return) result.peak_ep_return = m.ep_return;
        capture_env0(ctx, lenv, env_states,
                     (espec.type == EnvType::PluginGpu && espec.has_render && cfg.web_port > 0u) ? &gpu_rgba_buf : nullptr,
                     cur_difficulty, cfg.web_port > 0u, env0);
        dash.update(m, env0, is_last);
        if (live_view.is_open()) {
            live_view.tick(ctx, env_states, lenv.pso_env_render, cur_difficulty, m);
        }
    };

    // --save-every: the weights after `iters_done` iterations, saved as <save_path>.<steps>. Every command buffer
    // that writes them goes to ctx.queue, which runs them in order, so an empty buffer completes after them all.
    auto save_due = [&](uint32_t iters_done) {
        return cfg.save_every_iters > 0u && iters_done > 0u && (iters_done % cfg.save_every_iters) == 0u;
    };
    auto save_periodic = [&](uint32_t iters_done) {
        id<MTLCommandBuffer> fence = [ctx.queue commandBuffer];
        [fence commit];
        [fence waitUntilCompleted];
        char suffix[32];
        std::snprintf(suffix, sizeof suffix, ".%012llu",
                      static_cast<unsigned long long>(static_cast<uint64_t>(iters_done) * steps_per_iter));
        for (uint32_t p = 0; p < num_pols && !cfg.export_infer_path.empty(); ++p) {
            // Renamed into place, so another program can load the latest policy while training runs.
            const std::string path = (p == 0u) ? cfg.export_infer_path : (cfg.export_infer_path + ".p" + std::to_string(p));
            const size_t dot = path.rfind('.');
            const std::string tmp = path + ".tmp" + (dot == std::string::npos ? "" : path.substr(dot));
            if (!nets[p].export_infer(tmp) || std::rename(tmp.c_str(), path.c_str()) != 0) {
                std::fprintf(stderr, "[metalpuffer] ERROR: could not export %s\n", path.c_str());
            }
        }
        if (log_fp) std::fflush(log_fp);
        for (uint32_t p = 0; p < num_pols && !cfg.save_path.empty(); ++p) {
            const std::string base = (p == 0u) ? cfg.save_path : (cfg.save_path + ".p" + std::to_string(p));
            if (!nets[p].save_checkpoint(base + suffix)) {
                std::fprintf(stderr, "[metalpuffer] ERROR: could not save checkpoint %s%s\n", base.c_str(), suffix);
            }
        }
    };

    if (cfg.backend == BackendType::GPU && !cfg.async_mode) {
        // 1-Deep Pipelined Synchronous GPU Execution (Single-CmdBuf steady state + split timing probe every 32 iters).
        // Self-play too: league stats (opponent sampling, Elo) run one iteration behind the GPU.
        id<MTLCommandBuffer> prevRoll  = nil;
        id<MTLCommandBuffer> prevGae   = nil;
        id<MTLCommandBuffer> prevTrain = nil;
        id<MTLCommandBuffer> prevFirst = nil, prevTrainFirst = nil;  // first buffers of the iteration and of training
        uint64_t prev_after_v = 0;                                     // the CPU job prevTrain waits for, or 0
        bool     prev_split = true;
        uint32_t prev_it = 0, prev_buf = 0;
        int32_t  prev_opp = -1;
        float    prev_lr = cfg.lr;
        double   prev_end_wall = t_global_start;
        double   prev_gpu_end  = 0.0;   // GPUEndTime of the last finished command buffer (s)
        double   r_frac = 0.45, g_frac = 0.03, t_frac = 0.52;
        bool     prev_mega = mega_on;  // the rollout path the previous iteration used

        // GPU time of a command buffer not already covered by the one before it. Pipelined, a buffer's first encoder
        // can start while the previous buffer still runs (one that depends on nothing it writes, such as the
        // opponent's weight sync in its own profiling encoder); counting that overlap twice would overstate GPU time.
        auto gpu_ms_span = [&](id<MTLCommandBuffer> first, id<MTLCommandBuffer> last) -> double {
            const double start = std::max(first.GPUStartTime, prev_gpu_end);
            const double ms    = std::max(0.0, (last.GPUEndTime - start) * 1000.0);
            prev_gpu_end = std::max(prev_gpu_end, last.GPUEndTime);
            return ms;
        };
        auto gpu_ms = [&](id<MTLCommandBuffer> cb) -> double { return gpu_ms_span(cb, cb); };

        auto finish_prev_gpu = [&](bool is_last, id<MTLCommandBuffer> inflight_cmd) {
            if (!prevTrain) return;
            wait_share_committed(prev_after_v);
            [prevTrain waitUntilCompleted];
            double now_w = now_sec();
            double wall_ms = (now_w - prev_end_wall) * 1000.0;
            prev_end_wall = now_w;
            double r_ms = 0.0, g_ms = 0.0, t_ms = 0.0;
            if (prev_split) {
                r_ms = gpu_ms(prevRoll);
                g_ms = gpu_ms(prevGae);
                t_ms = gpu_ms_span(prevTrainFirst, prevTrain);
                if (mega_tune && prevRoll.status != MTLCommandBufferStatusCompleted) {  // its time is not a speed
                    std::fprintf(stderr, "[metalpuffer] WARNING: rollout autotune stopped: the %s command buffer failed\n",
                                 prev_mega ? "JIT megakernel" : "single-encoder");
                    mega_on   = !prev_mega;
                    mega_tune = false;
                }
                if (mega_tune && prev_it >= 1u && prev_it <= 6u) {
                    mega_tune_ms[prev_mega ? 1 : 0] += r_ms;
                    mega_tune_n[prev_mega ? 1 : 0] += 1u;
                    if (mega_tune_n[0] >= 3u && mega_tune_n[1] >= 3u) {
                        const double ms_single = mega_tune_ms[0] / mega_tune_n[0];
                        const double ms_mega   = mega_tune_ms[1] / mega_tune_n[1];
                        mega_on   = ms_mega < ms_single;
                        mega_tune = false;
                        if (!cfg.quiet) {
                            std::printf("[metalpuffer] Rollout autotune: JIT megakernel %.3f ms vs single-encoder %.3f ms -> %s\n",
                                        ms_mega, ms_single, mega_on ? "megakernel" : "single-encoder");
                        }
                    }
                }
                double tot_gpu = r_ms + g_ms + t_ms;
                if (tot_gpu > 1e-4) {
                    r_frac = r_ms / tot_gpu;
                    g_frac = g_ms / tot_gpu;
                    t_frac = t_ms / tot_gpu;
                }
            } else {
                double tot_gpu = gpu_ms_span(prevFirst, prevTrain);
                r_ms = tot_gpu * r_frac;
                g_ms = tot_gpu * g_frac;
                t_ms = tot_gpu * t_frac;
            }
            double s_ms = std::max(0.0, wall_ms - (r_ms + g_ms + t_ms));
            if (prof_on) {
                // The CPU share can split the final span into several physical command buffers.
                // Keep the trainer's elapsed times intact, including the gaps between submissions.
                const double span = r_ms + g_ms + t_ms;
                kprof.collect(prev_it, span, prevTrain, prev_split ? t_ms : span);
            }
            finish_iter_metrics(prev_it, prev_buf, prev_lr, prev_opp, r_ms, g_ms, t_ms, s_ms, is_last, inflight_cmd);
        };

        for (uint32_t it = 0; it < total_iters; ++it) {
            if (save_due(it)) {  // before iteration it commits anything: the weights are those after it iterations
                if (prevTrain) wait_share_committed(prev_after_v);
                save_periodic(it);
            }
            id<MTLCommandBuffer> curRoll = nil, curGae = nil, curTrain = nil, curFirst = nil, curTrainFirst = nil;
            uint64_t cur_after_v = 0;
            const uint32_t buf_idx = it & 1u;
            const float cur_lr = compute_iter_lr(it);
            cur_muon_lr = compute_iter_muon_lr(it);
            const bool tuning_it     = mega_tune && it >= 1u && it <= 6u;
            if (tuning_it) mega_on = ((it & 1u) == 1u);  // odd: megakernel, even: single-encoder
            const bool measure_split = (it < 4u) || tuning_it || ((it & 31u) == 0u) || (it + 1u == total_iters);
            const uint32_t slot      = zero_copy_boundary ? (it % num_slots)
                                                          : (any_lag ? (it % num_slots) : 0u);
            const uint32_t prev_slot = zero_copy_boundary ? ((it + num_slots - 1u) % num_slots)
                                                          : (any_lag ? ((it + num_slots - 1u) % num_slots) : 0u);
            const uint32_t next_slot = zero_copy_boundary ? ((it + 1u) % num_slots) : slot;
            lag_defer_ok = (it + 1u < total_iters);
            int32_t cur_opp = -1;
            if (self_play) {
                // The opponent net used two iterations ago has finished on the GPU, so it is free to overwrite.
                cur_opp = static_cast<int32_t>(sp_pool.sample_opponent(&host_rng));
                opp_cur = &opp_nets[it & 1u];
                sp_pool.load_into(static_cast<uint32_t>(cur_opp), *opp_cur);
            }

            @autoreleasepool {
                if (!contiguous_mb) fill_permutations(buf_idx);
                if (prof_on) kprof.begin_iteration(it);

                // Include command creation, encoding and the handoff to any CPU share worker.
                // Deferred commits and the wait for the previous iteration are outside this interval.
                const double submit_start = prof_on ? now_sec() : 0.0;
                if (measure_split) {
                    curRoll = [ctx.queue commandBufferWithUnretainedReferences];
                    encode_gpu_rollout(curRoll, slot, prev_slot, next_slot, it > 0u);
                    [curRoll commit];

                    curGae = [ctx.queue commandBufferWithUnretainedReferences];
                    encode_gae(curGae, slot);
                    [curGae commit];

                    curTrain = curTrainFirst = [ctx.queue commandBufferWithUnretainedReferences];
                    encode_ppo_train(curTrain, slot, buf_idx, cur_lr);
                    if (self_play) encode_sp_tail(curTrain, it);
                    submit_lag(curTrain);
                    cur_after_v = commit_cmd(curTrain);
                    curFirst = curRoll;
                } else {
                    // Single-CommandBuffer full PPO iteration (Rollout + GAE + Train, zero driver gaps!); with the CPU
                    // share, training continues in further buffers (encode_ppo_train moves curTrain on).
                    curTrain = curFirst = [ctx.queue commandBufferWithUnretainedReferences];
                    encode_gpu_rollout(curTrain, slot, prev_slot, next_slot, it > 0u);
                    encode_gae(curTrain, slot);
                    encode_ppo_train(curTrain, slot, buf_idx, cur_lr);
                    if (self_play) encode_sp_tail(curTrain, it);
                    submit_lag(curTrain);
                    cur_after_v = commit_cmd(curTrain);
                }

                if (prof_on) kprof.record_submission((now_sec() - submit_start) * 1000.0);
                inflight_after_v = cur_after_v;
                finish_prev_gpu(false, curTrain);
            }
            prevRoll = curRoll; prevGae = curGae; prevTrain = curTrain;
            prevFirst = curFirst; prevTrainFirst = curTrainFirst; prev_after_v = cur_after_v;
            prev_split = measure_split;
            prev_mega  = mega_on;
            prev_it = it; prev_buf = buf_idx; prev_lr = cur_lr; prev_opp = cur_opp;

            const bool is_last_it = (it + 1u == total_iters);
            const bool dist_due   = dist.enabled && ((((it + 1u) % dist.sync_every) == 0u) || is_last_it);
            if (dist_due) {
                finish_prev_gpu(is_last_it, nil);
                prevRoll = nil; prevGae = nil; prevTrain = nil;
                run_dist_sync(it, is_last_it);
                prev_end_wall = now_sec();
            }

            if (m.had_nan) {
                std::fprintf(stderr, "\n[metalpuffer] ERROR: NaN detected at iteration %u!\n", it);
                break;
            }
        }
        finish_prev_gpu(true, nil);
        if (!m.had_nan && save_due(m.iteration)) save_periodic(m.iteration);
    } else {
        for (uint32_t it = 0; it < total_iters; ++it) {
            @autoreleasepool {
                const uint32_t buf_idx = it & 1u;
                const float cur_lr = compute_iter_lr(it);
                cur_muon_lr = compute_iter_muon_lr(it);
                double iter_rollout_ms = 0.0, iter_gae_ms = 0.0, iter_train_ms = 0.0, iter_sync_ms = 0.0;
                const double t_iter_start = now_sec();

                int32_t opp_id = -1;
                if (self_play) {
                    opp_id = static_cast<int32_t>(sp_pool.sample_opponent(&host_rng));
                    sp_pool.load_into(static_cast<uint32_t>(opp_id), *opp_cur);
                }
                if (!contiguous_mb) fill_permutations(buf_idx);

                if (self_play && cfg.backend == BackendType::GPU) {
                    // Reached only with --async: GPU self-play otherwise runs in the pipelined loop above.
                    if (prof_on) kprof.begin_iteration(it);
                    const double submit_start = prof_on ? now_sec() : 0.0;
                    id<MTLCommandBuffer> cmdRoll = [ctx.queue commandBufferWithUnretainedReferences];
                    encode_gpu_rollout(cmdRoll, 0u, 0u, 0u, it > 0u);
                    [cmdRoll commit];

                    id<MTLCommandBuffer> cmdGae = [ctx.queue commandBufferWithUnretainedReferences];
                    encode_gae(cmdGae, 0u);
                    [cmdGae commit];

                    id<MTLCommandBuffer> cmdTrain = [ctx.queue commandBufferWithUnretainedReferences];
                    encode_ppo_train(cmdTrain, 0u, buf_idx, cur_lr);
                    [cmdTrain commit];
                    if (prof_on) kprof.record_submission((now_sec() - submit_start) * 1000.0);

                    [cmdTrain waitUntilCompleted];
                    double wall_ms = (now_sec() - t_iter_start) * 1000.0;
                    iter_rollout_ms = (cmdRoll.GPUEndTime  - cmdRoll.GPUStartTime)  * 1000.0;
                    iter_gae_ms     = (cmdGae.GPUEndTime   - cmdGae.GPUStartTime)   * 1000.0;
                    iter_train_ms   = (cmdTrain.GPUEndTime - cmdTrain.GPUStartTime) * 1000.0;
                    iter_sync_ms    = std::max(0.0, wall_ms - (iter_rollout_ms + iter_gae_ms + iter_train_ms));
                    if (prof_on) kprof.collect(it, iter_rollout_ms + iter_gae_ms + iter_train_ms, cmdTrain, iter_train_ms);
                } else if (!cfg.async_mode) {
                    double r0 = now_sec();
                    run_cpu_rollout(0u, 0u, it > 0u, iter_sync_ms);
                    iter_rollout_ms = (now_sec() - r0) * 1000.0;
                    if (prof_on) kprof.begin_iteration(it);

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
                    // Games on the CPU: the rollout is not split into kernels, only the update is.
                    if (prof_on) kprof.collect(it, iter_gae_ms + iter_train_ms, cmdTrain, iter_train_ms);
                } else {
                    const uint32_t train_slot = it & 1u;
                    const uint32_t roll_slot  = (it + 1u) & 1u;
                    if (cfg.backend == BackendType::GPU) {
                        id<MTLCommandBuffer> cmdTrain = [ctx.queue commandBufferWithUnretainedReferences];
                        encode_ppo_train(cmdTrain, train_slot, buf_idx, cur_lr);
                        [cmdTrain commit];

                        id<MTLCommandBuffer> cmdRoll = [ctx.queue commandBufferWithUnretainedReferences];
                        encode_gpu_rollout(cmdRoll, roll_slot, train_slot, roll_slot, true);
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
                finish_iter_metrics(it, buf_idx, cur_lr, opp_id, iter_rollout_ms, iter_gae_ms, iter_train_ms, iter_sync_ms, (it + 1u == total_iters), nil);
                if (!m.had_nan && save_due(it + 1u)) save_periodic(it + 1u);
                run_dist_sync(it, (it + 1u == total_iters));
                if (m.had_nan) {
                    std::fprintf(stderr, "\n[metalpuffer] ERROR: NaN detected at iteration %u!\n", it + 1u);
                    break;
                }
            }
        }
    }

    dist.close();
    if (prof_on) {
        // The update's shape, so a profile can be turned into rates without knowing the engine's defaults.
        std::printf("[profile] config: horizon=%u envs=%u hidden=%u layers=%u epochs=%u minibatches=%u "
                    "minibatch_samples=%u\n", T, B, net.hidden_size, net.num_layers, cfg.update_epochs,
                    cfg.num_minibatches, N_mb);
        kprof.print();
    }

    if (log_fp) {
        std::fclose(log_fp);
        log_fp = nullptr;
        if (!cfg.quiet) std::printf("[metalpuffer] Wrote structured JSONL metrics to %s\n", cfg.log_path.c_str());
    }
    if (best_save_count > 0u && !cfg.quiet) {
        std::printf("[metalpuffer] Auto-saved best checkpoint to %s (best_score=%.4f, updates=%u)\n",
                    cfg.save_best_path.c_str(), best_score, best_save_count);
    }

    live_view.close();
    dash.stop();

    if (espec.type == EnvType::PluginCpu && lenv.cpu_plugin.fn_close) {
        lenv.cpu_plugin.fn_close(env_states.raw_ptr, B);
    }

    if (!cfg.save_path.empty()) {
        for (uint32_t p = 0; p < num_pols; ++p) {
            std::string spath = (p == 0u) ? cfg.save_path : (cfg.save_path + ".p" + std::to_string(p));
            if (nets[p].save_checkpoint(spath) && !cfg.quiet) {
                std::printf("[metalpuffer] Saved checkpoint to %s (%.2f MB%s%s%s)\n",
                            spath.c_str(), nets[p].weights_arena.mb(),
                            nets[p].has_obs_rms ? " + obs_rms" : "",
                            nets[p].use_symlog ? " + symlog" : "",
                            nets[p].has_critic_obs() ? " + ctde" : "");
            }
        }
    }
    if (!cfg.export_infer_path.empty()) {
        for (uint32_t p = 0; p < num_pols; ++p) {
            std::string epath = (p == 0u) ? cfg.export_infer_path : (cfg.export_infer_path + ".p" + std::to_string(p));
            if (nets[p].export_infer(epath) && !cfg.quiet) {
                std::printf("[metalpuffer] Exported standalone inference weights to %s\n", epath.c_str());
            }
        }
    }

    result.final_metrics = m;
    result.success = !m.had_nan;
    return result;
}

// ============================================================================
// GPU Behavior Cloning Pretrainer (--bc <demos.bin>)
// ============================================================================
bool run_bc_training(const MetalCtx& ctx, const EngineConfig& cfg) {
    FILE* f = std::fopen(cfg.bc_demo_path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "[metalpuffer] ERROR: cannot open demo file '%s'\n", cfg.bc_demo_path.c_str());
        return false;
    }
    MPDemoHeader dh{};
    if (std::fread(&dh, sizeof(dh), 1, f) != 1 || dh.magic != 0x4D50444Du || dh.version != 1u || dh.num_transitions == 0) {
        std::fprintf(stderr, "[metalpuffer] ERROR: invalid MPDM demo header in '%s'\n", cfg.bc_demo_path.c_str());
        std::fclose(f);
        return false;
    }

    ActionSpec as{};
    if (dh.action_type == ACT_DISCRETE) as = ActionSpec::discrete(dh.branch_sizes[0]);
    else if (dh.action_type == ACT_MULTIDISCRETE) as = ActionSpec::multi_discrete(dh.branch_sizes, dh.action_branches);
    else as = ActionSpec::continuous(dh.action_branches, dh.action_type == ACT_CONTINUOUS_TANH);

    const uint64_t N_tot      = dh.num_transitions;
    const uint32_t obs_dim    = dh.obs_dim;
    const uint32_t O          = dh.actor_out_dim;
    const uint32_t O_pad      = (O + 3u) & ~3u;
    const uint32_t act_stride = as.action_stride();
    const bool     has_mask   = (dh.has_masks != 0u);

    std::vector<float>    all_obs(N_tot * obs_dim);
    std::vector<float>    all_dones(N_tot);
    std::vector<uint32_t> all_acts(N_tot * act_stride);
    std::vector<uint8_t>  all_masks(has_mask ? (N_tot * O) : 1u, 1u);

    bool ok = (std::fread(all_obs.data(),   sizeof(float),    all_obs.size(),   f) == all_obs.size()) &&
              (std::fread(all_dones.data(), sizeof(float),    all_dones.size(), f) == all_dones.size()) &&
              (std::fread(all_acts.data(),  sizeof(uint32_t), all_acts.size(),  f) == all_acts.size());
    if (ok && has_mask) {
        ok = (std::fread(all_masks.data(), sizeof(uint8_t), all_masks.size(), f) == all_masks.size());
    }
    std::fclose(f);
    if (!ok) {
        std::fprintf(stderr, "[metalpuffer] ERROR: truncated demo file '%s'\n", cfg.bc_demo_path.c_str());
        return false;
    }

    const uint32_t T = std::min<uint32_t>(cfg.bptt_horizon, static_cast<uint32_t>(std::max<uint64_t>(1ULL, N_tot)));
    const uint32_t num_seqs = static_cast<uint32_t>(N_tot / T);
    if (num_seqs == 0u) {
        std::fprintf(stderr, "[metalpuffer] ERROR: demo file has fewer transitions (%llu) than --bptt (%u)\n",
                     static_cast<unsigned long long>(N_tot), T);
        return false;
    }
    const uint32_t MB = std::min<uint32_t>(num_seqs, 256u);
    const uint32_t N_mb = T * MB;
    const uint32_t H = (cfg.hidden_size + 3u) & ~3u;
    const uint32_t L = std::min(cfg.num_layers, MAX_LAYERS);
    const bool use_fp16 = cfg.use_fp16;
    const ConvSpec conv_spec = ConvSpec::make(obs_dim, cfg.obs_c, cfg.obs_h, cfg.obs_w);
    const EntitySpec entity_spec = conv_spec.enabled()
        ? EntitySpec::make(obs_dim, 0u, 0u, 0u)
        : EntitySpec::make(obs_dim, cfg.entity_ego, cfg.entity_max, cfg.entity_dim, cfg.entity_embed, cfg.entity_heads, cfg.entity_self_attn);

    const uint32_t R_loop = (cfg.arch_type == ARCH_MLP) ? std::clamp(cfg.loop_depth == 0u ? 1u : cfg.loop_depth, 1u, MAX_LOOP_DEPTH) : 1u;
    PufferNet net;
    net.init(ctx, obs_dim, H, L, as, 0u, T, MB, cfg.seed, use_fp16, false, conv_spec, cfg.use_symlog, 0u, cfg.arch_type, true, entity_spec, R_loop);
    if (!cfg.load_path.empty()) {
        if (!net.load_checkpoint(cfg.load_path)) return false;
        if (use_fp16) net.sync_weights_to_fp16(ctx);
    }

    if (cfg.use_obs_rms) {
        net.has_obs_rms = true;
        const uint32_t rms_limit = entity_spec.enabled() ? entity_spec.ego_dim : obs_dim;
        for (uint32_t d = 0; d < rms_limit; ++d) {
            double mean = 0.0, m2 = 0.0;
            for (uint64_t i = 0; i < N_tot; ++i) {
                double x = static_cast<double>(all_obs[i * obs_dim + d]);
                double delta = x - mean;
                mean += delta / static_cast<double>(i + 1u);
                m2 += delta * (x - mean);
            }
            double var = m2 / std::max(1.0, static_cast<double>(N_tot));
            net.rms_count.host_ptr[d]   = static_cast<float>(N_tot);
            net.rms_mean.host_ptr[d]    = static_cast<float>(mean);
            net.rms_m2.host_ptr[d]      = static_cast<float>(m2);
            net.rms_inv_std.host_ptr[d] = static_cast<float>(1.0 / std::sqrt(var + 1e-8));
        }
    }

    Arena bc_arena;
    Tensor mb_obs_stage, mb_acts, mb_dones, mb_masks, bc_partials, norm_partials, met_t;
    bc_arena.reg(mb_obs_stage, {N_mb, net.obs_dim_pad}, use_fp16 ? sizeof(uint16_t) : sizeof(float));
    bc_arena.reg(mb_acts,  {N_mb, act_stride}, sizeof(uint32_t));
    bc_arena.reg(mb_dones, {N_mb});
    bc_arena.reg(mb_masks, {has_mask ? N_mb : 1u, has_mask ? O : 1u}, sizeof(uint8_t));
    bc_arena.reg(bc_partials,   {128u * 21u});
    bc_arena.reg(norm_partials, {128u});
    bc_arena.reg_bytes(met_t, sizeof(PpoMetricsBuf));
    bc_arena.finalize(ctx.device, "bc");

    id<MTLComputePipelineState> pso_bc_p1   = ctx.pso(use_fp16 ? "bc_loss_grad_p1_f16" : "bc_loss_grad_p1");
    id<MTLComputePipelineState> pso_ppo_fin = ctx.pso("ppo_loss_metrics_finalize");
    id<MTLComputePipelineState> pso_norm_p1 = ctx.pso("grad_norm_sq_p1");
    id<MTLComputePipelineState> pso_adamw   = ctx.pso(use_fp16 ? "adamw_fused_clip_step_f16" : "adamw_fused_clip_step");

    std::vector<uint32_t> seq_order(num_seqs);
    for (uint32_t i = 0; i < num_seqs; ++i) seq_order[i] = i;
    Pcg32 rng;
    pcg32_seed(&rng, cfg.seed ^ 0xBEEFCAFEULL, 99ULL);

    const uint32_t batches_per_epoch = std::max(1u, num_seqs / MB);
    const uint32_t padded_params = net.padded_param_count();
    uint64_t adam_step = 0ULL;
    const double t0 = now_sec();

    std::printf("[metalpuffer] Behavior Cloning: %llu transitions (%u seqs x T=%u, MB=%u) | arch=%s | obs=%u (%s) | action=%s | epochs=%u\n",
                static_cast<unsigned long long>(N_tot), num_seqs, T, MB,
                net.is_mlp() ? "mlp" : "mingru", obs_dim,
                (entity_spec.enabled() ? entity_spec.describe() : conv_spec.describe()).c_str(),
                as.describe().c_str(), cfg.bc_epochs);

    for (uint32_t ep = 0; ep < cfg.bc_epochs; ++ep) {
        for (uint32_t i = num_seqs - 1u; i > 0u; --i) {
            uint32_t j = pcg32_bounded(&rng, i + 1u);
            std::swap(seq_order[i], seq_order[j]);
        }
        const float frac = 1.0f - static_cast<float>(ep) / static_cast<float>(std::max(1u, cfg.bc_epochs));
        const float cur_lr = cfg.anneal_lr ? std::max(cfg.lr * frac, cfg.lr * 0.05f) : cfg.lr;
        double sum_nll = 0.0, sum_ent = 0.0, sum_acc = 0.0, sum_gn = 0.0;

        for (uint32_t bi = 0; bi < batches_per_epoch; ++bi) {
            adam_step += 1ULL;
            uint16_t* obs_f16 = reinterpret_cast<uint16_t*>(mb_obs_stage.raw_ptr);
            for (uint32_t b = 0; b < MB; ++b) {
                uint32_t sq = seq_order[(bi * MB + b) % num_seqs];
                for (uint32_t t = 0; t < T; ++t) {
                    uint64_t src_i = static_cast<uint64_t>(sq) * T + t;
                    uint32_t dst_i = t * MB + b;
                    mb_dones.host_ptr[dst_i] = (t == 0u) ? 1.0f : all_dones[src_i];
                    for (uint32_t k = 0; k < act_stride; ++k) {
                        mb_acts.u32_ptr()[dst_i * act_stride + k] = all_acts[src_i * act_stride + k];
                    }
                    if (has_mask) {
                        std::memcpy(mb_masks.u8_ptr() + dst_i * O, &all_masks[src_i * O], O);
                    }
                    for (uint32_t d = 0; d < net.obs_dim_pad; ++d) {
                        float v = 0.0f;
                        if (d < obs_dim) {
                            v = all_obs[src_i * obs_dim + d];
                            if (net.has_obs_rms) v = std::clamp((v - net.rms_mean.host_ptr[d]) * net.rms_inv_std.host_ptr[d], -10.0f, 10.0f);
                        }
                        if (use_fp16) obs_f16[dst_i * net.obs_dim_pad + d] = f32_to_f16_bits(v);
                        else          mb_obs_stage.host_ptr[dst_i * net.obs_dim_pad + d] = v;
                    }
                }
            }

            PpoLossParams pp{};
            pp.N = N_mb; pp.actor_out_dim = O; pp.actor_out_pad = O_pad;
            pp.action_type = as.action_type; pp.action_branches = as.action_branches;
            pp.use_action_mask = has_mask ? 1u : 0u;
            pp.ent_coef = cfg.ent_coef * 0.1f;
            pp.grad_scale = use_fp16 ? 1.0f : (1.0f / static_cast<float>(N_mb));
            for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) pp.branch_sizes[i] = as.branch_sizes[i];

            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
                {
                    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                    [blit copyFromBuffer:mb_obs_stage.buf sourceOffset:mb_obs_stage.offset_bytes
                                toBuffer:net.t_obs.buf    destinationOffset:net.t_obs.offset_bytes
                                    size:mb_obs_stage.byte_size()];
                    [blit endEncoding];
                }
                net.encode_train_forward(cmd, mb_dones);
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setBuffer:net.t_logits.buf   offset:net.t_logits.offset_bytes   atIndex:0];
                    [enc setBuffer:mb_acts.buf        offset:mb_acts.offset_bytes        atIndex:1];
                    [enc setBuffer:net.t_d_logits.buf offset:net.t_d_logits.offset_bytes atIndex:2];
                    [enc setBuffer:net.t_d_values.buf offset:net.t_d_values.offset_bytes atIndex:3];
                    [enc setBuffer:bc_partials.buf    offset:bc_partials.offset_bytes    atIndex:4];
                    [enc setBuffer:net.log_std.buf    offset:net.log_std.offset_bytes    atIndex:5];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:6];
                    [enc setBuffer:mb_masks.buf       offset:mb_masks.offset_bytes       atIndex:7];
                    dispatch_groups(enc, pso_bc_p1, 128u, 256u);

                    [enc setBuffer:bc_partials.buf   offset:bc_partials.offset_bytes   atIndex:0];
                    [enc setBuffer:met_t.buf         offset:met_t.offset_bytes         atIndex:1];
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
                    const AdamWParams ap{padded_params, 128u, cur_lr, beta1, beta2, 1e-5f, cfg.weight_decay, cfg.max_grad_norm, bc1_inv, bc2_inv};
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
                        [enc setBuffer:met_t.buf                 offset:met_t.offset_bytes atIndex:6];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    } else {
                        [enc setBuffer:net.weights_arena.buf offset:0 atIndex:0];
                        [enc setBuffer:net.grads_arena.buf   offset:0 atIndex:1];
                        [enc setBuffer:net.opt_m_arena.buf   offset:0 atIndex:2];
                        [enc setBuffer:net.opt_v_arena.buf   offset:0 atIndex:3];
                        [enc setBuffer:norm_partials.buf     offset:norm_partials.offset_bytes atIndex:4];
                        [enc setBuffer:met_t.buf             offset:met_t.offset_bytes atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    }
                    dispatch_1d(enc, pso_adamw, padded_params, 256u);
                    [enc endEncoding];
                }
                [cmd commit];
                [cmd waitUntilCompleted];
            }
            const PpoMetricsBuf* mb = met_t.ptr<PpoMetricsBuf>();
            sum_nll += mb->pg_loss; sum_ent += mb->ent_loss; sum_acc += mb->clipfrac; sum_gn += mb->grad_norm;
        }
        if ((ep == 0u) || ((ep + 1u) % std::max(1u, cfg.bc_epochs / 5u) == 0u) || (ep + 1u == cfg.bc_epochs)) {
            double inv_b = 1.0 / static_cast<double>(batches_per_epoch);
            std::printf("  [BC %3u/%3u] nll=%.4f | ent=%.3f | %s=%.4f | gn=%.2f | lr=%.1e\n",
                        ep + 1u, cfg.bc_epochs, sum_nll * inv_b, sum_ent * inv_b,
                        mp_is_continuous(as.action_type) ? "mse" : "acc",
                        sum_acc * inv_b, sum_gn * inv_b, cur_lr);
        }
    }

    std::printf("[metalpuffer] Behavior Cloning finished in %.3fs\n", now_sec() - t0);
    if (!cfg.save_path.empty()) {
        if (net.save_checkpoint(cfg.save_path)) {
            std::printf("[metalpuffer] Saved BC checkpoint to %s\n", cfg.save_path.c_str());
        }
    }
    if (!cfg.export_infer_path.empty()) {
        if (net.export_infer(cfg.export_infer_path)) {
            std::printf("[metalpuffer] Exported BC inference weights to %s\n", cfg.export_infer_path.c_str());
        }
    }
    return true;
}

// ============================================================================
// Sub-Second Policy Evaluator (+ Demo Recorder & HTML5 Replay Inspector)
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
        std::fprintf(stderr, "[metalpuffer] ERROR: cannot read checkpoint header from '%s'\n", cfg.load_path.c_str());
        return res;
    }

    const ConvSpec conv_spec = ConvSpec::make(hdr.obs_dim, hdr.conv_c_in, hdr.conv_h_in, hdr.conv_w_in,
                                              hdr.conv_c1 > 0u ? hdr.conv_c1 : 16u,
                                              hdr.conv_c2 > 0u ? hdr.conv_c2 : 32u);
    const EntitySpec entity_spec = EntitySpec::make(hdr.obs_dim, hdr.entity_ego, hdr.entity_max, hdr.entity_dim,
                                                    hdr.entity_embed > 0u ? hdr.entity_embed : 64u,
                                                    hdr.entity_heads > 0u ? hdr.entity_heads : 4u,
                                                    hdr.entity_self_attn != 0u);
    const bool has_frontend = conv_spec.enabled() || entity_spec.enabled();
    const bool h2h      = (espec.agents_per_env == 2u) && (cfg.self_play || !cfg.eval_opp_path.empty());
    const bool has_mask = espec.has_action_mask;
    const uint32_t c_obs_dim = espec.critic_obs_dim;
    const uint32_t c_obs_pad = (c_obs_dim > 0u) ? ((c_obs_dim + 3u) & ~3u) : 0u;
    const bool has_cobs = (c_obs_dim > 0u);
    const float eval_diff = std::clamp(cfg.difficulty, 0.0f, 1.0f);

    const uint32_t K_agents = std::max(1u, espec.agents_per_env);
    const uint32_t b_align  = (cfg.backend == BackendType::CPU || h2h) ? (2u * K_agents) : K_agents;
    const uint32_t B        = align_num_envs(std::min(cfg.num_envs, std::max(64u, cfg.eval_episodes * K_agents)), b_align);
    const uint32_t B_half   = B / 2u;
    const bool     use_fp16 = cfg.use_fp16;
    const bool     gpu_obs_f16 = (cfg.backend == BackendType::GPU) && use_fp16;
    ActionSpec act_spec     = espec.act_spec;
    if (mp_is_continuous(act_spec.action_type) && mp_is_continuous(hdr.action_type)) {
        act_spec.action_type = hdr.action_type;
    }
    const uint32_t O           = act_spec.actor_out_dim;
    const uint32_t act_stride  = act_spec.action_stride();
    const uint32_t obs_dim     = espec.obs_dim;
    const uint32_t obs_dim_pad = (obs_dim + 3u) & ~3u;
    const uint32_t H           = hdr.hidden_size;
    const uint32_t L           = hdr.num_layers;
    const uint32_t R_loop      = (hdr.loop_depth > 0u) ? hdr.loop_depth : 1u;
    const size_t   h_elem_bytes = use_fp16 ? sizeof(uint16_t) : sizeof(float);
    const uint32_t mask_cols   = has_mask ? O : 1u;

    const uint32_t rollout_batch = (cfg.backend == BackendType::CPU || h2h) ? B_half : B;
    PufferNet net;
    net.init(ctx, obs_dim, H, L, act_spec, rollout_batch, 0u, 0u, cfg.seed, use_fp16, false, conv_spec, hdr.use_symlog != 0u, hdr.critic_obs_dim, hdr.arch_type, true, entity_spec, R_loop);
    if (!net.load_checkpoint(cfg.load_path)) return res;
    if (use_fp16) net.sync_weights_to_fp16(ctx);

    PufferNet opp_net;
    bool opp_deterministic = false;
    if (h2h) {
        ConvSpec opp_conv = conv_spec;
        EntitySpec opp_entity = entity_spec;
        uint32_t opp_H = H, opp_L = L, opp_R = R_loop, opp_cobs = hdr.critic_obs_dim, opp_arch = hdr.arch_type;
        bool opp_symlog = net.use_symlog;
        if (!cfg.eval_opp_path.empty()) {
            CheckpointHeader ohdr{};
            if (!PufferNet::peek_checkpoint(cfg.eval_opp_path, ohdr)) {
                std::fprintf(stderr, "[metalpuffer] ERROR: cannot read opponent checkpoint '%s'\n", cfg.eval_opp_path.c_str());
                return res;
            }
            opp_H = ohdr.hidden_size; opp_L = ohdr.num_layers; opp_R = (ohdr.loop_depth > 0u) ? ohdr.loop_depth : 1u;
            opp_symlog = (ohdr.use_symlog != 0u);
            opp_cobs = ohdr.critic_obs_dim; opp_arch = ohdr.arch_type;
            opp_conv = ConvSpec::make(ohdr.obs_dim, ohdr.conv_c_in, ohdr.conv_h_in, ohdr.conv_w_in,
                                      ohdr.conv_c1 > 0u ? ohdr.conv_c1 : 16u, ohdr.conv_c2 > 0u ? ohdr.conv_c2 : 32u);
            opp_entity = EntitySpec::make(ohdr.obs_dim, ohdr.entity_ego, ohdr.entity_max, ohdr.entity_dim,
                                          ohdr.entity_embed > 0u ? ohdr.entity_embed : 64u,
                                          ohdr.entity_heads > 0u ? ohdr.entity_heads : 4u,
                                          ohdr.entity_self_attn != 0u);
        }
        opp_net.init(ctx, obs_dim, opp_H, opp_L, act_spec, B_half, 0u, 0u, cfg.seed + 7777ULL, use_fp16, false, opp_conv, opp_symlog, opp_cobs, opp_arch, true, opp_entity, opp_R);
        if (!cfg.eval_opp_path.empty()) {
            if (!opp_net.load_checkpoint(cfg.eval_opp_path)) return res;
            if (use_fp16) opp_net.sync_weights_to_fp16(ctx);
            opp_deterministic = cfg.eval_deterministic;
        }
    }

    const bool rec_demos  = !cfg.record_demos_path.empty();
    const bool rec_replay = !cfg.record_eval_path.empty();
    const bool step_by_step = rec_demos || rec_replay;
    const bool eval_io_private = (cfg.backend == BackendType::GPU) && !step_by_step;

    Arena eval_gpu_arena, eval_io_arena;
    Arena& eval_buf_arena = eval_io_private ? eval_gpu_arena : eval_io_arena;
    const uint32_t obs_cols  = gpu_obs_f16 ? obs_dim_pad : obs_dim;
    const uint32_t cobs_cols = has_cobs ? (gpu_obs_f16 ? c_obs_pad : c_obs_dim) : 1u;
    const size_t   obs_elem  = gpu_obs_f16 ? sizeof(uint16_t) : sizeof(float);
    Tensor obs_buf, cobs_buf, mask_buf, act_buf, lp_buf, val_buf, rew_buf, done_buf, h_state, h_state_opp, rng_buf, env_states, stats_tensor, gpu_rgba_buf;
    Tensor cpu_term, cpu_trunc;

    eval_buf_arena.reg(obs_buf,  {B, obs_cols},   obs_elem);
    eval_buf_arena.reg(cobs_buf, {has_cobs ? B : 1u, cobs_cols}, obs_elem);
    eval_buf_arena.reg(mask_buf, {B, mask_cols},  sizeof(uint8_t));
    eval_buf_arena.reg(act_buf,  {B, act_stride}, sizeof(uint32_t));
    eval_gpu_arena.reg(lp_buf,   {B});
    eval_buf_arena.reg(val_buf,  {B});
    eval_buf_arena.reg(rew_buf,  {B});
    eval_buf_arena.reg(done_buf, {B});
    eval_buf_arena.reg(h_state,  {L, h2h ? B_half : B, H}, h_elem_bytes);
    if (h2h) eval_gpu_arena.reg(h_state_opp, {opp_net.num_layers, B_half, opp_net.hidden_size}, h_elem_bytes);
    eval_gpu_arena.reg_bytes(rng_buf, static_cast<size_t>(B) * sizeof(Pcg32));
    eval_buf_arena.reg_bytes(env_states, static_cast<size_t>(B) * espec.state_bytes);
    eval_io_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf));
    if (espec.type == EnvType::PluginGpu && espec.has_render && !cfg.record_eval_path.empty()) {
        eval_io_arena.reg_bytes(gpu_rgba_buf, static_cast<size_t>(MP_RENDER_SIZE) * MP_RENDER_SIZE * 4u);
    }
    if (cfg.backend == BackendType::CPU) {
        eval_io_arena.reg(cpu_term,  {B}, sizeof(uint8_t));
        eval_io_arena.reg(cpu_trunc, {B}, sizeof(uint8_t));
    }
    eval_gpu_arena.finalize(ctx.device, "eval_gpu", true);
    eval_io_arena.finalize(ctx.device, "eval_io", false);
    stats_tensor.ptr<EpisodeStatsBuf>()->num_metrics = espec.num_custom_metrics;

    const size_t half_obs_bytes  = static_cast<size_t>(B_half) * obs_cols * obs_elem;
    const size_t half_cobs_bytes = has_cobs ? (static_cast<size_t>(B_half) * cobs_cols * obs_elem) : 0u;
    const size_t h_layer_stride  = static_cast<size_t>(h2h ? B_half : B) * H * h_elem_bytes;
    const size_t h_opp_stride    = h2h ? (static_cast<size_t>(B_half) * opp_net.hidden_size * h_elem_bytes) : 0u;
    const size_t half_h_bytes    = static_cast<size_t>(B_half) * H * h_elem_bytes;
    const uint32_t gpu_step_threads = (espec.type == EnvType::PluginGpu && K_agents > 1u) ? (B / K_agents) : B;

    MPSMatrix* m_gpu_obs = (!net.has_obs_rms && (gpu_obs_f16 || obs_dim == obs_dim_pad) && !has_frontend && !h2h)
        ? make_mps_matrix(obs_buf, B, obs_cols, 0, gpu_obs_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32) : nil;
    MPSMatrix* m_half_obs[2] = {nil, nil};
    if ((cfg.backend == BackendType::GPU && h2h && (gpu_obs_f16 || obs_dim == obs_dim_pad)) ||
        (cfg.backend == BackendType::CPU && !use_fp16 && obs_dim == obs_dim_pad)) {
        MPSDataType odt = gpu_obs_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        if (!has_frontend) m_half_obs[0] = make_mps_matrix(obs_buf, B_half, obs_cols, 0, odt);
        if (!h2h ? !has_frontend : (!opp_net.conv.enabled() && !opp_net.entity.enabled()))
            m_half_obs[1] = make_mps_matrix(obs_buf, B_half, obs_cols, half_obs_bytes, odt);
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        eval_gpu_arena.clear_gpu(cmd);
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
                               static_cast<uint32_t>(cfg.seed >> 32),
                               act_stride, O, eval_diff, c_obs_dim, c_obs_pad, 0u, 0u};
            [enc setBuffer:env_states.buf offset:env_states.offset_bytes atIndex:0];
            [enc setBuffer:obs_buf.buf    offset:obs_buf.offset_bytes    atIndex:1];
            [enc setBytes:&ep length:sizeof(ep) atIndex:2];
            [enc setBuffer:mask_buf.buf   offset:mask_buf.offset_bytes   atIndex:3];
            [enc setBuffer:cobs_buf.buf   offset:cobs_buf.offset_bytes   atIndex:4];
            dispatch_1d(enc, lenv.pso_env_init, gpu_step_threads);

            if (eval_io_private) {
                float one_f = 1.0f;
                [enc setBuffer:done_buf.buf offset:done_buf.offset_bytes atIndex:0];
                [enc setBytes:&B     length:sizeof(B)     atIndex:1];
                [enc setBytes:&one_f length:sizeof(one_f) atIndex:2];
                dispatch_1d(enc, ctx.pso("fill_f32"), B);
            }
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
    if (cfg.backend == BackendType::CPU) {
        init_cpu_envs(lenv, env_states.raw_ptr, obs_buf.host_ptr,
                      has_cobs ? cobs_buf.host_ptr : nullptr,
                      has_mask ? mask_buf.u8_ptr() : nullptr,
                      B, cfg.seed, eval_diff);
    }
    if (!eval_io_private) {
        for (uint32_t b = 0; b < B; ++b) done_buf.host_ptr[b] = 1.0f;
    }

    std::vector<float>    demo_obs, demo_dones;
    std::vector<uint32_t> demo_acts;
    std::vector<uint8_t>  demo_masks;
    const uint32_t demo_envs = std::min<uint32_t>(h2h ? B_half : B, 32u);
    const uint64_t demo_cap  = static_cast<uint64_t>(cfg.eval_episodes) * 256ULL;

    ReplayEpisode cur_ep{}, best_ep{}, worst_ep{};
    bool has_recorded_ep = false;
    const uint32_t max_replay_eps = std::min<uint32_t>(cfg.eval_episodes, 32u);
    uint32_t replay_eps_done = 0u;
    Env0Snapshot rsnap{};

    const uint32_t num_cm = espec.num_custom_metrics;
    std::vector<double> ep_rets, ep_lens;
    std::vector<double> cm_vals[MAX_CUSTOM_METRICS];
    ep_rets.reserve(cfg.eval_episodes + 256);
    ep_lens.reserve(cfg.eval_episodes + 256);
    for (uint32_t c = 0; c < num_cm; ++c) cm_vals[c].reserve(cfg.eval_episodes + 256);

    uint32_t last_idx = 0;
    const uint32_t chunk_steps = step_by_step ? 1u : 32u;
    const uint64_t max_steps = std::max<uint64_t>(5000000ULL, static_cast<uint64_t>(cfg.eval_episodes) * 2048ULL);
    uint64_t total_steps = 0;

    const double t0 = now_sec();
    const EnvKernelParams ep{B, obs_dim, obs_dim_pad, 0u, 0u, act_stride, O, eval_diff, c_obs_dim, c_obs_pad, 0u, 0u};

    auto eval_gpu_half = [&](id<MTLCommandBuffer> cmd, const PufferNet& pnet, int half_idx, bool det) {
        const uint32_t rows = (half_idx >= 0) ? B_half : B;
        const size_t src_off = obs_buf.offset_bytes + ((half_idx == 1) ? half_obs_bytes : 0u);
        const bool direct = !pnet.has_obs_rms && (gpu_obs_f16 || obs_dim == obs_dim_pad);
        id<MTLBuffer> obuf = obs_buf.buf; size_t ooff = src_off; uint32_t ostride = obs_cols;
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
        id<MTLBuffer> h_buf   = use_opp_h ? h_state_opp.buf : h_state.buf;
        size_t        h_off   = use_opp_h ? h_state_opp.offset_bytes : (h_state.offset_bytes + ((!h2h && half_idx == 1) ? half_h_bytes : 0u));
        size_t        h_str   = use_opp_h ? h_opp_stride : h_layer_stride;
        const Tensor* xf = pnet.encode_rollout_body(
            cmd, obuf, ooff, ostride, omat,
            done_buf.buf, done_buf.offset_bytes + elem_off * sizeof(float),
            h_buf, h_off, h_str, h_buf, h_off
        );
        if (pnet.has_critic_obs() && has_cobs) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            BiasActParams bp{rows, c_obs_dim, c_obs_pad, pnet.has_obs_rms ? 1.0f : 0.0f};
            [enc setBuffer:cobs_buf.buf           offset:cobs_buf.offset_bytes + ((half_idx == 1) ? half_cobs_bytes : 0u) atIndex:0];
            [enc setBuffer:pnet.r_c_obs_work.buf  offset:pnet.r_c_obs_work.offset_bytes  atIndex:1];
            [enc setBuffer:pnet.c_rms_mean.buf    offset:pnet.c_rms_mean.offset_bytes    atIndex:2];
            [enc setBuffer:pnet.c_rms_inv_std.buf offset:pnet.c_rms_inv_std.offset_bytes atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            dispatch_2d(enc, gpu_obs_f16 ? pnet.pso_norm_obs_f16 : pnet.pso_norm_obs_f32, c_obs_pad, rows, 32u, 8u);
            [enc endEncoding];
            pnet.encode_rollout_critic_ctde(cmd, pnet.m_r_c_obs_work, val_buf.buf, val_buf.offset_bytes + elem_off * sizeof(float));
        }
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

    std::vector<float> pre_obs_snap;
    std::vector<float> pre_dones_snap;
    std::vector<uint8_t> pre_masks_snap;
    std::vector<uint8_t> pre_replay_masks_snap;
    std::vector<uint8_t> pre_rgba_snap;

    const uint32_t min_replay_eps = rec_replay ? std::min<uint32_t>(cfg.eval_episodes, 8u) : 0u;
    const uint64_t min_demo_trans = rec_demos  ? std::min<uint64_t>(demo_cap, static_cast<uint64_t>(demo_envs) * 256ULL) : 0ULL;

    LiveView eval_live_view;
    if (cfg.live_render && cfg.backend == BackendType::GPU) {
        eval_live_view.open(ctx, espec, B);
    }

    while ((ep_rets.size() < cfg.eval_episodes ||
            (rec_replay && replay_eps_done < min_replay_eps) ||
            (rec_demos  && demo_dones.size() < min_demo_trans)) &&
           total_steps < max_steps) {
        if (rec_demos && demo_dones.size() < demo_cap) {
            pre_obs_snap.resize(static_cast<size_t>(demo_envs) * obs_dim);
            pre_dones_snap.resize(demo_envs);
            if (has_mask) pre_masks_snap.resize(static_cast<size_t>(demo_envs) * O);
            const uint16_t* o16 = reinterpret_cast<const uint16_t*>(obs_buf.raw_ptr);
            for (uint32_t b = 0; b < demo_envs; ++b) {
                pre_dones_snap[b] = done_buf.host_ptr[b];
                for (uint32_t d = 0; d < obs_dim; ++d) {
                    pre_obs_snap[b * obs_dim + d] = gpu_obs_f16 ? f16_bits_to_f32(o16[b * obs_cols + d]) : obs_buf.host_ptr[b * obs_cols + d];
                }
                if (has_mask) std::memcpy(&pre_masks_snap[b * O], mask_buf.u8_ptr() + b * O, O);
            }
        }
        if (rec_replay && replay_eps_done < max_replay_eps) {
            capture_env0(ctx, lenv, env_states,
                         (espec.type == EnvType::PluginGpu && espec.has_render) ? &gpu_rgba_buf : nullptr,
                         eval_diff, true, rsnap);
            if (rsnap.has_rgba) {
                pre_rgba_snap = rsnap.rgba;
            } else {
                pre_rgba_snap.resize(static_cast<size_t>(MP_RENDER_SIZE) * MP_RENDER_SIZE * 4u);
                render_builtin_rgba(rsnap, pre_rgba_snap.data(), MP_RENDER_SIZE, MP_RENDER_SIZE);
            }
            if (has_mask) {
                pre_replay_masks_snap.assign(mask_buf.u8_ptr(), mask_buf.u8_ptr() + O);
            }
        }

        @autoreleasepool {
            if (cfg.backend == BackendType::GPU) {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
                if (!h2h && use_fp16 && net.is_mlp() && !has_frontend && !has_cobs) {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    for (uint32_t st = 0; st < chunk_steps; ++st) {
                        if (net.can_fused_mlp_rollout()) {
                            net.encode_rollout_mlp_fused_sample(
                                enc, obs_buf.buf, obs_buf.offset_bytes,
                                rng_buf.buf,  rng_buf.offset_bytes,
                                act_buf.buf,  act_buf.offset_bytes,
                                lp_buf.buf,   lp_buf.offset_bytes,
                                val_buf.buf,  val_buf.offset_bytes,
                                mask_buf.buf, mask_buf.offset_bytes,
                                net.has_obs_rms, has_mask, cfg.eval_deterministic
                            );
                        } else {
                            id<MTLBuffer> obuf = obs_buf.buf;
                            size_t ooff = obs_buf.offset_bytes;
                            if (net.has_obs_rms) {
                                BiasActParams bp{B, obs_dim, obs_dim_pad, 1.0f};
                                [enc setBuffer:obs_buf.buf         offset:obs_buf.offset_bytes         atIndex:0];
                                [enc setBuffer:net.r_obs_work.buf  offset:net.r_obs_work.offset_bytes  atIndex:1];
                                [enc setBuffer:net.rms_mean.buf    offset:net.rms_mean.offset_bytes    atIndex:2];
                                [enc setBuffer:net.rms_inv_std.buf offset:net.rms_inv_std.offset_bytes atIndex:3];
                                [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                                dispatch_2d(enc, net.pso_norm_obs_f16, obs_dim_pad, B, 32u, 8u);
                                obuf = net.r_obs_work.buf;
                                ooff = net.r_obs_work.offset_bytes;
                            }
                            const Tensor* xf = net.encode_rollout_mlp_in_enc(enc, obuf, ooff);
                            net.encode_rollout_heads_sample(
                                enc, xf,
                                rng_buf.buf,  rng_buf.offset_bytes,
                                act_buf.buf,  act_buf.offset_bytes,
                                lp_buf.buf,   lp_buf.offset_bytes,
                                val_buf.buf,  val_buf.offset_bytes,
                                mask_buf.buf, mask_buf.offset_bytes,
                                has_mask, cfg.eval_deterministic
                            );
                        }
                        [enc setBuffer:env_states.buf   offset:env_states.offset_bytes   atIndex:0];
                        [enc setBuffer:act_buf.buf      offset:act_buf.offset_bytes      atIndex:1];
                        [enc setBuffer:obs_buf.buf      offset:obs_buf.offset_bytes      atIndex:2];
                        [enc setBuffer:rew_buf.buf      offset:rew_buf.offset_bytes      atIndex:3];
                        [enc setBuffer:done_buf.buf     offset:done_buf.offset_bytes     atIndex:4];
                        [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes atIndex:5];
                        [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                        [enc setBuffer:mask_buf.buf     offset:mask_buf.offset_bytes     atIndex:7];
                        [enc setBuffer:cobs_buf.buf     offset:cobs_buf.offset_bytes     atIndex:8];
                        dispatch_1d(enc, lenv.pso_env_step, gpu_step_threads);
                    }
                    [enc endEncoding];
                } else {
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
                        [enc setBuffer:cobs_buf.buf     offset:cobs_buf.offset_bytes     atIndex:8];
                        dispatch_1d(enc, lenv.pso_env_step, gpu_step_threads);
                        [enc endEncoding];
                    }
                }
                [cmd commit];
                [cmd waitUntilCompleted];
                total_steps += static_cast<uint64_t>(B) * chunk_steps;
            } else {
                auto launch_half = [&](uint32_t half, const PufferNet& pnet, bool det) -> id<MTLCommandBuffer> {
                    id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
                    const bool direct = !use_fp16 && !pnet.has_obs_rms && (obs_dim == obs_dim_pad);
                    id<MTLBuffer> obuf = obs_buf.buf; size_t ooff = obs_buf.offset_bytes + half * half_obs_bytes;
                    uint32_t ostride = obs_dim; MPSMatrix* omat = m_half_obs[half];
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
                    id<MTLBuffer> h_buf  = use_opp_h ? h_state_opp.buf : h_state.buf;
                    size_t        h_off  = use_opp_h ? h_state_opp.offset_bytes : (h_state.offset_bytes + ((!h2h && half == 1u) ? half_h_bytes : 0u));
                    size_t        h_str  = use_opp_h ? h_opp_stride : h_layer_stride;
                    const Tensor* xf = pnet.encode_rollout_body(
                        cmd, obuf, ooff, ostride, omat,
                        done_buf.buf, done_buf.offset_bytes + static_cast<size_t>(half) * B_half * sizeof(float),
                        h_buf, h_off, h_str, h_buf, h_off
                    );
                    if (pnet.has_critic_obs() && has_cobs) {
                        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                        BiasActParams bp{B_half, c_obs_dim, c_obs_pad, pnet.has_obs_rms ? 1.0f : 0.0f};
                        [enc setBuffer:cobs_buf.buf           offset:cobs_buf.offset_bytes + half * half_cobs_bytes atIndex:0];
                        [enc setBuffer:pnet.r_c_obs_work.buf  offset:pnet.r_c_obs_work.offset_bytes  atIndex:1];
                        [enc setBuffer:pnet.c_rms_mean.buf    offset:pnet.c_rms_mean.offset_bytes    atIndex:2];
                        [enc setBuffer:pnet.c_rms_inv_std.buf offset:pnet.c_rms_inv_std.offset_bytes atIndex:3];
                        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                        dispatch_2d(enc, use_fp16 ? pnet.pso_cast_obs : pnet.pso_norm_obs_f32, c_obs_pad, B_half, 32u, 8u);
                        [enc endEncoding];
                        pnet.encode_rollout_critic_ctde(cmd, pnet.m_r_c_obs_work, val_buf.buf,
                                                        val_buf.offset_bytes + static_cast<size_t>(half) * B_half * sizeof(float));
                    }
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
                penv.critic_obs     = has_cobs ? cobs_buf.host_ptr : nullptr;
                penv.critic_obs_dim = c_obs_dim;
                penv.difficulty     = eval_diff;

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

        if (rec_demos && demo_dones.size() < demo_cap) {
            for (uint32_t b = 0; b < demo_envs && demo_dones.size() < demo_cap; ++b) {
                demo_obs.insert(demo_obs.end(), &pre_obs_snap[b * obs_dim], &pre_obs_snap[(b + 1u) * obs_dim]);
                demo_dones.push_back(pre_dones_snap[b]);
                for (uint32_t k = 0; k < act_stride; ++k) demo_acts.push_back(act_buf.u32_ptr()[b * act_stride + k]);
                if (has_mask) demo_masks.insert(demo_masks.end(), &pre_masks_snap[b * O], &pre_masks_snap[(b + 1u) * O]);
            }
        }
        if (rec_replay && replay_eps_done < max_replay_eps) {
            ReplayStep rs{};
            rs.reward = rew_buf.host_ptr[0];
            rs.value  = val_buf.host_ptr[0];
            double h2 = 0.0;
            if (L > 0u) {
                const uint16_t* h16 = reinterpret_cast<const uint16_t*>(h_state.raw_ptr);
                for (uint32_t h = 0; h < H; ++h) {
                    float hv = use_fp16 ? f16_bits_to_f32(h16[h]) : h_state.host_ptr[h];
                    h2 += static_cast<double>(hv) * hv;
                }
            }
            rs.h_norm = static_cast<float>(std::sqrt(h2));
            rs.actions.resize(act_stride);
            for (uint32_t k = 0; k < act_stride; ++k) {
                rs.actions[k] = mp_is_continuous(act_spec.action_type)
                    ? act_buf.host_ptr[k]
                    : static_cast<float>(act_buf.i32_ptr()[k]);
            }
            if (has_mask) rs.mask = pre_replay_masks_snap;
            rs.rgba = pre_rgba_snap;
            if (cur_ep.steps.size() < 512u) {
                cur_ep.steps.push_back(std::move(rs));
            }
            cur_ep.total_return += rew_buf.host_ptr[0];
            if (done_buf.host_ptr[0] != 0.0f || cur_ep.steps.size() >= 512u) {
                if (!has_recorded_ep) {
                    best_ep = cur_ep; worst_ep = cur_ep; has_recorded_ep = true;
                } else {
                    if (cur_ep.total_return > best_ep.total_return)  best_ep  = cur_ep;
                    if (cur_ep.total_return < worst_ep.total_return) worst_ep = cur_ep;
                }
                cur_ep = ReplayEpisode{};
                replay_eps_done++;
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
        if (eval_live_view.is_open()) {
            RuntimeMetrics em{};
            em.env_name         = espec.name;
            em.iteration        = static_cast<uint32_t>(ep_rets.size());
            em.total_iterations = cfg.eval_episodes;
            if (!ep_rets.empty()) {
                double s = 0.0;
                for (double v : ep_rets) s += v;
                em.ep_return = static_cast<float>(s / static_cast<double>(ep_rets.size()));
            }
            eval_live_view.tick(ctx, env_states, lenv.pso_env_render, eval_diff, em);
        }
    }
    eval_live_view.close();

    if (espec.type == EnvType::PluginCpu && lenv.cpu_plugin.fn_close) {
        lenv.cpu_plugin.fn_close(env_states.raw_ptr, B);
    }

    if (rec_demos && !demo_dones.empty()) {
        // Reorder from [step, env] into contiguous [env, step] sequences so MinGRU recurrence is unbroken!
        const size_t n_steps_rec = demo_dones.size() / demo_envs;
        const uint64_t n_trans   = static_cast<uint64_t>(n_steps_rec) * demo_envs;
        std::vector<float>    ord_obs(n_trans * obs_dim);
        std::vector<float>    ord_dones(n_trans);
        std::vector<uint32_t> ord_acts(n_trans * act_stride);
        std::vector<uint8_t>  ord_masks(has_mask ? (n_trans * O) : 1u);
        for (uint32_t b = 0; b < demo_envs; ++b) {
            for (size_t st = 0; st < n_steps_rec; ++st) {
                size_t src = st * demo_envs + b;
                size_t dst = static_cast<size_t>(b) * n_steps_rec + st;
                std::memcpy(&ord_obs[dst * obs_dim], &demo_obs[src * obs_dim], obs_dim * sizeof(float));
                ord_dones[dst] = (st == 0u) ? 1.0f : demo_dones[src];
                std::memcpy(&ord_acts[dst * act_stride], &demo_acts[src * act_stride], act_stride * sizeof(uint32_t));
                if (has_mask) std::memcpy(&ord_masks[dst * O], &demo_masks[src * O], O);
            }
        }
        FILE* df = std::fopen(cfg.record_demos_path.c_str(), "wb");
        if (df) {
            MPDemoHeader dh{};
            dh.magic = 0x4D50444Du; dh.version = 1u;
            dh.obs_dim = obs_dim; dh.action_type = act_spec.action_type;
            dh.action_branches = act_spec.action_branches;
            for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) dh.branch_sizes[i] = act_spec.branch_sizes[i];
            dh.actor_out_dim = O; dh.has_masks = has_mask ? 1u : 0u;
            dh.num_transitions = n_trans;
            std::fwrite(&dh, sizeof(dh), 1, df);
            std::fwrite(ord_obs.data(),   sizeof(float),    ord_obs.size(),   df);
            std::fwrite(ord_dones.data(), sizeof(float),    ord_dones.size(), df);
            std::fwrite(ord_acts.data(),  sizeof(uint32_t), ord_acts.size(),  df);
            if (has_mask) std::fwrite(ord_masks.data(), sizeof(uint8_t), ord_masks.size(), df);
            std::fclose(df);
            std::printf("[metalpuffer] Recorded %llu transitions (%u trajectories x %zu steps) to %s\n",
                        static_cast<unsigned long long>(n_trans), demo_envs, n_steps_rec, cfg.record_demos_path.c_str());
        }
    }

    if (rec_replay) {
        if (!has_recorded_ep && !cur_ep.steps.empty()) { best_ep = cur_ep; worst_ep = cur_ep; has_recorded_ep = true; }
        if (has_recorded_ep && write_replay_inspector(cfg.record_eval_path, espec.name, act_spec,
                                                      MP_RENDER_SIZE, MP_RENDER_SIZE, eval_diff, best_ep, worst_ep)) {
            std::printf("[metalpuffer] Wrote interactive Replay Inspector to %s (best=%.3f [%zu steps], worst=%.3f [%zu steps])\n",
                        cfg.record_eval_path.c_str(), best_ep.total_return, best_ep.steps.size(),
                        worst_ep.total_return, worst_ep.steps.size());
        }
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
            sum_r += ep_rets[i]; sum_l += ep_lens[i];
            min_r = std::min(min_r, ep_rets[i]); max_r = std::max(max_r, ep_rets[i]);
            for (uint32_t c = 0; c < num_cm; ++c) sum_cm[c] += cm_vals[c][i];
        }
        double mean_r = sum_r / static_cast<double>(n_eps);
        double var_r = 0.0;
        for (size_t i = 0; i < n_eps; ++i) { double d = ep_rets[i] - mean_r; var_r += d * d; }
        res.mean_return = mean_r;
        res.std_return  = std::sqrt(var_r / static_cast<double>(n_eps));
        res.min_return  = min_r;
        res.max_return  = max_r;
        res.mean_length = sum_l / static_cast<double>(n_eps);
        for (uint32_t c = 0; c < num_cm; ++c) res.custom_metric_means[c] = sum_cm[c] / static_cast<double>(n_eps);
        res.success     = true;
    }

    std::printf("\n[metalpuffer] Eval %s (%s, %s, %s%s%s%s, diff=%.2f): %llu episodes in %.3fs (%.0f SPS)\n"
                "  return = %.3f +/- %.3f  [min=%.3f, max=%.3f]  |  mean_len = %.1f",
                espec.name.c_str(),
                (cfg.backend == BackendType::GPU) ? "gpu" : "cpu",
                cfg.eval_deterministic ? "deterministic" : "stochastic",
                use_fp16 ? "fp16" : "fp32",
                net.has_obs_rms ? "+obs_rms" : "",
                net.use_symlog ? "+symlog" : "",
                h2h ? (cfg.eval_opp_path.empty() ? " vs random-policy" : " vs opponent-ckpt") : "",
                eval_diff,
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
