#pragma once

#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <mach-o/dyld.h>
#include <unistd.h>
#include <CommonCrypto/CommonDigest.h>

#include "../shaders/common.h"
#include "../envs/plugin_abi.h"
#include "arena.hpp"

namespace mp {

static constexpr uint32_t MAX_LAYERS     = 8;
static constexpr uint32_t MAX_LOOP_STEPS = MAX_LAYERS * MAX_LOOP_DEPTH;

enum class EnvType : uint32_t {
    Squared   = ENV_SQUARED,
    Snake     = ENV_SNAKE,
    Breakout  = ENV_BREAKOUT,
    PluginCpu = ENV_PLUGIN_CPU,
    PluginGpu = ENV_PLUGIN_GPU,
};

enum class BackendType : uint32_t {
    GPU = 0,
    CPU = 1,
};

// ============================================================================
// General Action Space Descriptor (Discrete, MultiDiscrete, Continuous Gaussian)
// ============================================================================
struct ActionSpec {
    uint32_t action_type     = ACT_DISCRETE;
    uint32_t action_branches = 1;
    uint32_t branch_sizes[MAX_ACT_BRANCHES] = {1, 0, 0, 0, 0, 0, 0, 0};
    uint32_t actor_out_dim   = 1;

    uint32_t action_stride() const { return action_branches; }
    uint32_t log_std_dim() const { return mp_is_continuous(action_type) ? action_branches : 0u; }

    static ActionSpec discrete(uint32_t A) {
        ActionSpec s{};
        s.action_type     = ACT_DISCRETE;
        s.action_branches = 1u;
        s.branch_sizes[0] = A;
        s.actor_out_dim   = A;
        return s;
    }

    static ActionSpec multi_discrete(const uint32_t* sizes, uint32_t K) {
        ActionSpec s{};
        s.action_type     = ACT_MULTIDISCRETE;
        s.action_branches = K;
        uint32_t sum = 0u;
        for (uint32_t i = 0; i < K && i < MAX_ACT_BRANCHES; ++i) {
            s.branch_sizes[i] = sizes[i];
            sum += sizes[i];
        }
        s.actor_out_dim = sum;
        return s;
    }

    static ActionSpec continuous(uint32_t D, bool squashed = false) {
        ActionSpec s{};
        s.action_type     = squashed ? ACT_CONTINUOUS_TANH : ACT_CONTINUOUS;
        s.action_branches = D;
        s.branch_sizes[0] = D;
        s.actor_out_dim   = D;
        return s;
    }

    static ActionSpec continuous_tanh(uint32_t D) { return continuous(D, true); }

    bool valid(std::string* err = nullptr) const {
        if (action_type == ACT_DISCRETE) {
            if (action_branches != 1u || branch_sizes[0] < 2u || branch_sizes[0] > MAX_ACT_HEAD_DIM) {
                if (err) *err = "Discrete action space requires 2 <= num_actions <= 32";
                return false;
            }
            return actor_out_dim == branch_sizes[0];
        } else if (action_type == ACT_MULTIDISCRETE) {
            if (action_branches == 0u || action_branches > MAX_ACT_BRANCHES) {
                if (err) *err = "MultiDiscrete requires 1..8 branches";
                return false;
            }
            uint32_t sum = 0u;
            for (uint32_t i = 0; i < action_branches; ++i) {
                if (branch_sizes[i] < 2u) {
                    if (err) *err = "Each MultiDiscrete branch must have size >= 2";
                    return false;
                }
                sum += branch_sizes[i];
            }
            if (sum > MAX_ACT_HEAD_DIM) {
                if (err) *err = "MultiDiscrete sum(branch_sizes) must be <= 32";
                return false;
            }
            return actor_out_dim == sum;
        } else if (mp_is_continuous(action_type)) {
            if (action_branches == 0u || action_branches > MAX_CONT_DIM) {
                if (err) *err = "Continuous action_dim must be in 1..16";
                return false;
            }
            return actor_out_dim == action_branches;
        }
        if (err) *err = "Unknown action_type";
        return false;
    }

    std::string describe() const {
        if (action_type == ACT_DISCRETE) return "discrete(" + std::to_string(branch_sizes[0]) + ")";
        if (action_type == ACT_CONTINUOUS) return "continuous(" + std::to_string(action_branches) + ")";
        if (action_type == ACT_CONTINUOUS_TANH) return "continuous_tanh(" + std::to_string(action_branches) + ")";
        std::string out = "multidiscrete(";
        for (uint32_t i = 0; i < action_branches; ++i) {
            if (i > 0) out += ",";
            out += std::to_string(branch_sizes[i]);
        }
        out += ")";
        return out;
    }
};

// ============================================================================
// Optional Spatial Conv2D Front-End Spec (Hybrid [C, H, W] + Trailing Scalars)
// ============================================================================
struct ConvSpec {
    uint32_t c_in = 0, h_in = 0, w_in = 0;
    uint32_t c1 = 0, h1 = 0, w1 = 0, s1 = 1;
    uint32_t c2 = 0, h2 = 0, w2 = 0, s2 = 1;
    uint32_t flat_dim   = 0;
    uint32_t enc_in_dim = 0;

    bool enabled() const { return c_in > 0u && h_in > 0u && w_in > 0u; }
    uint32_t c1_out_elems() const { return c1 * h1 * w1; }
    uint32_t c2_out_elems() const { return c2 * h2 * w2; }
    uint32_t k1() const { return c_in * 9u; }
    uint32_t k1_pad() const { return (c_in * 9u + 3u) & ~3u; }
    uint32_t k2() const { return c1 * 9u; }
    uint32_t k2_pad() const { return (c1 * 9u + 3u) & ~3u; }
    bool use_mps_gemm(uint32_t max_N) const {
        if (!enabled() || max_N == 0u) return false;
        size_t e1 = static_cast<size_t>(max_N) * h1 * w1 * k1_pad();
        size_t e2 = static_cast<size_t>(max_N) * h2 * w2 * k2_pad();
        return std::max(e1, e2) <= 67108864ULL; // <= 128 MB FP16 / 256 MB FP32
    }

    static ConvSpec make(uint32_t obs_dim, uint32_t C, uint32_t H, uint32_t W,
                         uint32_t c1_ch = 16u, uint32_t c2_ch = 32u) {
        ConvSpec s{};
        if (C == 0u || H == 0u || W == 0u) {
            s.enc_in_dim = obs_dim;
            return s;
        }
        if (C * H * W > obs_dim) {
            std::fprintf(stderr, "[metalpuffer] WARNING: obs-shape %ux%ux%u=%u exceeds obs_dim=%u; disabling Conv2D\n",
                         C, H, W, C * H * W, obs_dim);
            s.enc_in_dim = obs_dim;
            return s;
        }
        s.c_in = C; s.h_in = H; s.w_in = W;
        s.c1 = (std::max(4u, c1_ch) + 3u) & ~3u;
        s.s1 = (std::min(H, W) >= 8u) ? 2u : 1u;
        s.h1 = (H + 2u - 3u) / s.s1 + 1u;
        s.w1 = (W + 2u - 3u) / s.s1 + 1u;
        s.c2 = (std::max(4u, c2_ch) + 3u) & ~3u;
        s.s2 = (std::min(s.h1, s.w1) >= 4u) ? 2u : 1u;
        s.h2 = (s.h1 + 2u - 3u) / s.s2 + 1u;
        s.w2 = (s.w1 + 2u - 3u) / s.s2 + 1u;
        s.flat_dim = obs_dim - C * H * W;
        s.enc_in_dim = s.c2 * s.h2 * s.w2 + s.flat_dim;
        return s;
    }

    std::string describe() const {
        if (!enabled()) return "mlp";
        return "conv2d(" + std::to_string(c_in) + "x" + std::to_string(h_in) + "x" + std::to_string(w_in) +
               "->" + std::to_string(c1) + "x" + std::to_string(h1) + "x" + std::to_string(w1) +
               "->" + std::to_string(c2) + "x" + std::to_string(h2) + "x" + std::to_string(w2) +
               (flat_dim > 0 ? ("+" + std::to_string(flat_dim)) : "") + ")";
    }
};

// ============================================================================
// Optional Permutation-Invariant Entity Cross-Attention Front-End Spec
// Layout: obs = [ego (ego_dim) | entity_0 (ent_dim) | ... | entity_{K-1} (ent_dim)]
// Last feature of each entity slot (ent[e, ent_dim - 1] > 0.5) is the active mask.
// ============================================================================
struct EntitySpec {
    uint32_t ego_dim      = 0;
    uint32_t max_entities = 0;
    uint32_t ent_dim      = 0;
    uint32_t embed_dim    = 0;
    uint32_t num_heads    = 0;
    uint32_t enc_in_dim   = 0;
    bool     self_attn    = false;

    bool enabled() const { return ego_dim > 0u && max_entities > 0u && ent_dim >= 2u && embed_dim > 0u && num_heads > 0u; }
    uint32_t ego_pad() const { return (ego_dim + 3u) & ~3u; }
    uint32_t ent_pad() const { return (ent_dim + 3u) & ~3u; }
    uint32_t head_dim() const { return (num_heads > 0u) ? (embed_dim / num_heads) : 0u; }

    static EntitySpec make(uint32_t obs_dim, uint32_t ego, uint32_t max_ent, uint32_t edim,
                           uint32_t emb = 64u, uint32_t heads = 4u, bool self_attn_ = false) {
        EntitySpec s{};
        if (ego == 0u || max_ent == 0u || edim < 2u) {
            s.enc_in_dim = obs_dim;
            return s;
        }
        if (max_ent > MAX_ENTITIES || ego + max_ent * edim > obs_dim) {
            std::fprintf(stderr, "[metalpuffer] WARNING: entity-obs (%u,%u,%u) invalid for obs_dim=%u (max_ent<=%u); disabling\n",
                         ego, max_ent, edim, obs_dim, MAX_ENTITIES);
            s.enc_in_dim = obs_dim;
            return s;
        }
        uint32_t nh = std::clamp(heads, 1u, 8u);
        uint32_t raw_dh = (emb + nh - 1u) / nh;
        uint32_t dh = 4u;
        while (dh < raw_dh && dh < MAX_ENT_HEAD_DIM) dh <<= 1u;
        uint32_t dm = nh * dh;
        s.ego_dim      = ego;
        s.max_entities = max_ent;
        s.ent_dim      = edim;
        s.embed_dim    = dm;
        s.num_heads    = nh;
        s.enc_in_dim   = ego + 2u * dm;
        s.self_attn    = self_attn_;
        return s;
    }

    std::string describe() const {
        if (!enabled()) return "none";
        return "entity(ego=" + std::to_string(ego_dim) + ",K=" + std::to_string(max_entities) +
               "x" + std::to_string(ent_dim) + ",d=" + std::to_string(embed_dim) +
               ",h=" + std::to_string(num_heads) + (self_attn ? ",self-attn" : "") + ")";
    }
};

struct EnvSpec {
    EnvType     type               = EnvType::Squared;
    std::string name               = "squared";
    uint32_t    obs_dim            = SQUARED_OBS_DIM;
    uint32_t    critic_obs_dim     = 0;
    ActionSpec  act_spec           = ActionSpec::discrete(SQUARED_ACTIONS);
    size_t      state_bytes        = sizeof(SquaredState);
    uint32_t    agents_per_env     = 1;
    bool        has_action_mask    = false;
    bool        has_render         = false;
    uint32_t    obs_c              = 0;
    uint32_t    obs_h              = 0;
    uint32_t    obs_w              = 0;
    uint32_t    entity_ego         = 0;
    uint32_t    entity_max         = 0;
    uint32_t    entity_dim         = 0;
    uint32_t    num_custom_metrics = 0;
    std::string custom_metric_names[MAX_CUSTOM_METRICS];
};

inline EnvSpec get_env_spec(EnvType t) {
    EnvSpec s{};
    switch (t) {
        case EnvType::Squared:
            s.type = EnvType::Squared; s.name = "squared"; s.obs_dim = SQUARED_OBS_DIM;
            s.act_spec = ActionSpec::discrete(SQUARED_ACTIONS); s.state_bytes = sizeof(SquaredState);
            return s;
        case EnvType::Snake:
            s.type = EnvType::Snake; s.name = "snake"; s.obs_dim = SNAKE_OBS_DIM;
            s.act_spec = ActionSpec::discrete(SNAKE_ACTIONS); s.state_bytes = sizeof(SnakeState);
            return s;
        case EnvType::Breakout:
            s.type = EnvType::Breakout; s.name = "breakout"; s.obs_dim = BREAKOUT_OBS_DIM;
            s.act_spec = ActionSpec::discrete(BREAKOUT_ACTIONS); s.state_bytes = sizeof(BreakoutState);
            return s;
        default:
            return s;
    }
}

inline bool parse_env_name(const std::string& s, EnvType& out) {
    if (s == "squared")  { out = EnvType::Squared;  return true; }
    if (s == "snake")    { out = EnvType::Snake;    return true; }
    if (s == "breakout") { out = EnvType::Breakout; return true; }
    return false;
}

// --init: how PufferNet's weights start. Uniform is PufferLib's rule (PufferNet::init_weights_uniform).
enum class InitMode : uint32_t { Orthogonal = 0, Uniform = 1 };
// --opt: AdamW on every parameter, or Muon on the weight matrices in scope and AdamW on the rest (muon.hpp).
enum class OptKind : uint32_t { AdamW = 0, Muon = 1 };
// --muon-scope: All is every weight matrix, as PufferLib; Trunk leaves the actor and critic heads on AdamW.
enum class MuonScope : uint32_t { All = 0, Trunk = 1 };
// --lr-schedule: Linear is the decay to a 2% floor; Cosine is PufferLib's (algo_opts.hpp, scheduled_lr).
enum class LrSchedule : uint32_t { Linear = 0, Cosine = 1 };

struct EngineConfig {
    EnvType     env                = EnvType::Squared;
    BackendType backend            = BackendType::GPU;
    bool        backend_explicit   = false;
    uint32_t    num_envs           = 4096;
    uint32_t    bptt_horizon       = 16;
    uint32_t    hidden_size        = 128;
    uint32_t    num_layers         = 2;
    uint32_t    loop_depth         = 1; // 1 = standard MLP, 2..4 = SRAM-pinned looped-depth residual MLP
    uint32_t    arch_type          = ARCH_MINGRU;
    uint32_t    update_epochs      = 2;
    uint32_t    num_minibatches    = 4;
    uint64_t    total_steps        = 4000000ULL;
    float       lr                 = 3e-3f;
    float       gamma              = 0.99f;
    float       gae_lambda         = 0.95f;
    float       clip_coef          = 0.2f;
    float       vf_coef            = 0.5f;
    float       ent_coef           = 0.01f;
    float       max_grad_norm      = 0.5f;
    float       weight_decay       = 0.0f;
    // v2 learning options (bench/v2/PLAN.md); each default leaves the engine as it was. See algo_opts.hpp.
    bool        clamp_rewards      = false; // --clamp-rewards: advantages read rewards clamped to [-1, 1]
    float       vf_clip_coef       = 0.0f;  // --vf-clip-coef: the value loss's clip range; 0 uses clip_coef
    InitMode    init_mode          = InitMode::Orthogonal; // --init orthogonal|uniform
    bool        gae_recompute      = false; // --gae-recompute: each minibatch's advantages from its own forward
    bool        fused_rollout      = false; // --fused-rollout: the rollout's policy body as one dispatch
    bool        fused_env_rollout  = false; // --fused-env-rollout: JIT-fused T-step policy + env_step + bootstrap megakernel
    bool        fused_train_fwd    = false; // --fused-train-fwd: the training forward up to the heads, likewise
    bool        fused_train_bwd    = false; // --fused-train-bwd: each layer's training backward, likewise
    bool        fused_gather       = false; // --fused-gather: the fused forward gathers the minibatch's observations
    bool        fused_scan         = false; // --fused-scan: 8-simdgroup parallel affine fwd + 4-layer transcendental-free bwd
    bool        fused_heads        = false; // --fused-heads: inline critic fwd + single-pass actor/PPO-loss/head-bwd
    bool        cpu_mingru         = false; // --cpu-mingru: zero-staleness UMA CPU+SME2 recurrent co-training
    bool        hl_gauss           = false; // --hl-gauss: 32-bin Fisher-normalized HL-Gauss distributional critic
    bool        vtrace_lag         = false; // --vtrace-lag: IMPALA V-Trace off-policy truncation on 1-lagged CPU share
    bool        rms_norm           = false; // --rms-norm: zero-DRAM per-layer post-Highway register RMSNorm (H=32 FP16)
    bool        use_bf16           = false; // --bf16: native Apple9 bfloat16 + hardware simdgroup_bfloat8x8 MMA
    bool        m4_maxout          = false; // --m4-maxout: enable all M4-fused rollout + learner kernels for active arch
    OptKind     opt                = OptKind::AdamW;     // --opt adamw|muon
    MuonScope   muon_scope         = MuonScope::All;     // --muon-scope all|trunk
    std::string muon_input_gains;                        // Optional diagonal encoder preconditioner
    float       muon_lr            = 0.015f;             // --muon-lr: PufferLib's default learning rate
    float       muon_momentum      = 0.95f;              // --muon-momentum: PufferLib's default
    LrSchedule  lr_schedule        = LrSchedule::Linear; // --lr-schedule linear|cosine
    float       min_lr_ratio       = 0.0f;               // --min-lr-ratio: the cosine's floor, as a share of the rate
    bool        adv_norm           = true;               // --no-adv-norm clears it: the loss takes raw advantages
    bool        use_fp16           = true;
    bool        use_obs_rms        = false;
    bool        use_symlog         = false;
    bool        squash_actions     = false;
    uint32_t    obs_c              = 0;
    uint32_t    obs_h              = 0;
    uint32_t    obs_w              = 0;
    bool        entity_obs_explicit = false;
    uint32_t    entity_ego         = 0;
    uint32_t    entity_max         = 0;
    uint32_t    entity_dim         = 0;
    uint32_t    entity_embed       = 64;
    uint32_t    entity_heads       = 4;
    bool        entity_self_attn   = false;
    // Intrinsic Curiosity (GPU Random Network Distillation)
    float       rnd_coef           = 0.0f;
    float       rnd_lr             = 1e-3f;
    // Algorithm selection ("ppo" or off-policy GPU "td3")
    std::string algo               = "ppo";
    uint32_t    replay_size        = 262144;
    uint32_t    td3_batch_size     = 1024;
    uint32_t    td3_updates_per_step = 2;
    uint32_t    td3_policy_delay   = 2;
    uint32_t    td3_warmup_steps   = 8192;
    float       td3_tau            = 0.02f;
    float       td3_explore_noise  = 0.15f;
    float       td3_policy_noise   = 0.2f;
    float       td3_noise_clip     = 0.5f;
    bool        self_play          = false;
    uint32_t    sp_pool_size       = 12;
    uint32_t    sp_snapshot_every  = 15;
    uint32_t    num_policies       = 1;
    bool        anneal_lr          = true;
    float       target_kl          = 0.0f; // >0 enables IsaacGym-style adaptive-KL LR schedule
    bool        async_mode         = false;
    bool        no_tui             = false;
    bool        quiet              = false;
    bool        live_render        = false; // --render: zero-copy 120 Hz AppKit + CAMetalLayer live GPU grid viewport
    uint32_t    web_port           = 0;
    uint64_t    seed               = 42ULL;
    std::string save_path;
    std::string save_best_path;
    uint32_t    save_every_iters   = 0;     // --save-every N: also save <save_path>.<steps> every N iterations
    std::string log_path;
    std::string load_path;
    std::string export_infer_path;
    std::string env_lib_path;
    std::string env_metal_path;
    std::string bc_demo_path;
    uint32_t    bc_epochs          = 20;
    std::string kl_ref_path;
    float       kl_coef            = 0.0f;
    std::string curriculum_metric;
    float       curr_target        = 0.85f;
    float       curr_step          = 0.05f;
    float       difficulty         = 0.0f;
    bool        eval_mode          = false;
    uint32_t    eval_episodes      = 500;
    bool        eval_deterministic = true;
    std::string eval_opp_path;
    std::string record_demos_path;
    std::string record_eval_path;
    // Multi-Mac Distributed Metal Engine (Zero-dependency POSIX TCP / Thunderbolt Bridge)
    std::string dist_master;             // host:port (empty = single-node)
    uint32_t    dist_rank          = 0;
    uint32_t    dist_world         = 1;
    uint32_t    dist_sync_every    = 4;  // iterations between AllReduce / PBT checks
    std::string dist_mode          = "sync"; // "sync" (Local-SGD/DiLoCo) or "pbt" (async)
    float       dist_momentum      = 0.0f;   // DiLoCo outer momentum beta (0.0 = exact FedAvg)
};

struct RuntimeMetrics {
    uint64_t total_steps      = 0;
    uint64_t target_steps     = 0;
    uint64_t total_episodes   = 0;
    uint32_t iteration        = 0;
    uint32_t total_iterations = 0;

    double elapsed_sec        = 0.0;
    double total_sps          = 0.0;
    double trained_sps        = 0.0; // counted steps the learner(s) train on, per second (self-play: half)
    double rollout_sps        = 0.0;
    double train_sps          = 0.0;

    double rollout_ms         = 0.0;
    double gae_ms             = 0.0;
    double train_ms           = 0.0;
    double sync_ms            = 0.0;

    float ep_return           = 0.0f;
    float ep_length           = 0.0f;
    float policy_loss         = 0.0f;
    float value_loss          = 0.0f;
    float entropy             = 0.0f;
    float approx_kl           = 0.0f;
    float clipfrac            = 0.0f;
    float grad_norm           = 0.0f;
    float lr                  = 0.0f;
    bool  had_nan             = false;

    uint32_t    num_custom_metrics = 0;
    std::string custom_metric_names[MAX_CUSTOM_METRICS];
    float       custom_metric_vals[MAX_CUSTOM_METRICS] = {};

    bool     self_play_active = false;
    float    elo              = 1000.0f;
    uint32_t sp_pool_count    = 0;
    int32_t  sp_opp_id        = -1;

    bool     curriculum_active = false;
    float    difficulty        = 0.0f;
    uint32_t num_policies      = 1;
    bool     has_critic_obs    = false;

    bool     dist_active       = false;
    bool     dist_is_pbt       = false;
    uint32_t dist_rank         = 0;
    uint32_t dist_world        = 1;
    double   cluster_sps       = 0.0;
    double   dist_sync_ms      = 0.0;
    uint64_t dist_exploits     = 0;

    std::string device_name;
    std::string env_name;
    std::string backend_name;
    uint32_t    num_envs      = 0;
    uint32_t    hidden_size   = 0;
    size_t      total_params  = 0;
    double      uma_mb        = 0.0;
};

// ============================================================================
// Pre-allocated MPS GEMM & Matrix Helpers (FP32 & Mixed-Precision FP16)
// ============================================================================
inline MPSMatrix* make_mps_matrix_dt(
    id<MTLBuffer> buf,
    size_t offset_bytes,
    uint32_t rows,
    uint32_t cols,
    size_t row_bytes,
    MPSDataType dt
) {
    MPSMatrixDescriptor* desc = [MPSMatrixDescriptor
        matrixDescriptorWithRows:rows
                         columns:cols
                        rowBytes:row_bytes
                        dataType:dt];
    return [[MPSMatrix alloc] initWithBuffer:buf offset:offset_bytes descriptor:desc];
}

inline MPSMatrix* make_mps_matrix(id<MTLBuffer> buf, size_t offset_bytes, uint32_t rows, uint32_t cols, MPSDataType dt = MPSDataTypeFloat32) {
    size_t esz = (dt == MPSDataTypeFloat16) ? sizeof(uint16_t) : sizeof(float);
    return make_mps_matrix_dt(buf, offset_bytes, rows, cols, static_cast<size_t>(cols) * esz, dt);
}

inline MPSMatrix* make_mps_matrix(const Tensor& t, uint32_t rows, uint32_t cols, size_t extra_offset_bytes = 0, MPSDataType dt = MPSDataTypeFloat32) {
    size_t esz = (dt == MPSDataTypeFloat16) ? sizeof(uint16_t) : sizeof(float);
    return make_mps_matrix_dt(t.buf, t.offset_bytes + extra_offset_bytes, rows, cols, static_cast<size_t>(cols) * esz, dt);
}

// Apple's fp16 MPS GEMM slows down 1.5-4.5x once its result has more than this many rows: [N x 128] x [128 x 384]
// runs at 3.41 TFLOPS at N = 32,768 and 1.47 at N = 32,769 (measured on an M4, macOS 26.5;
// bench/cross-platform/optimization/PLAN.md).
constexpr uint32_t kMpsFastRows = 32768u;

inline MPSMatrixMultiplication* make_mps_gemm(
    id<MTLDevice> device,
    bool transA,
    bool transB,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    double alpha = 1.0,
    double beta = 0.0
) {
    return [[MPSMatrixMultiplication alloc] initWithDevice:device
                                             transposeLeft:transA
                                            transposeRight:transB
                                                resultRows:M
                                             resultColumns:N
                                           interiorColumns:K
                                                     alpha:alpha
                                                      beta:beta];
}

// The options of every kernel that steps an env or updates weights: IEEE arithmetic and precise functions, to match the
// C11 side. Before macOS 15 the only switch is fastMathEnabled, and it is on by default.
inline void use_precise_math(MTLCompileOptions* opts) {
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
}

// ============================================================================
// Metal Context: Device, Command Queue, Metallib / Dual Fast+Precise Shader Build
// ============================================================================
struct MetalCtx {
    id<MTLDevice>       device  = nil;
    id<MTLCommandQueue> queue   = nil;
    id<MTLLibrary>      lib_nn  = nil;
    id<MTLLibrary>      lib_env = nil;
    id<MTLLibrary>      lib_opt   = nil;  // shaders/opt.metal: its own library, so it cannot change lib_nn's kernels
    id<MTLLibrary>      lib_fused  = nil;  // shaders/fused.metal: its own library for the same reason, fast math
    id<MTLLibrary>      lib_bf16   = nil;  // shaders/bf16.metal: Metal 3.1+ native Apple9 bfloat + simdgroup_bfloat8x8
    id<MTLLibrary>      lib_render = nil;  // shaders/render.metal: zero-copy 120 Hz GPU grid viewport compute kernels
    id<MTLBinaryArchive> bin_archive = nil;
    std::string         device_name;
    std::string         shader_dir;
    std::string         pso_cache_path;
    uint64_t            unified_mem_bytes = 0;
    bool                loaded_from_metallib = false;
    bool                pso_cache_hit = false;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    static std::string read_text_file(const std::string& path) {
        std::ifstream f(path);
        if (!f.is_open()) return "";
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    }

    static std::string exe_dir() {
        uint32_t sz = 0;
        _NSGetExecutablePath(nullptr, &sz);
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) != 0) return ".";
        size_t slash = buf.find_last_of('/');
        return (slash == std::string::npos) ? "." : buf.substr(0, slash);
    }

    static std::string strip_common_include(const std::string& src, const std::string& sdir = "") {
        static const char* kLibHeaders[] = {"physics2d.h", "xpbd.h", "xpbd3.h", "metalhuman.h", "futures.h", "drive.h",
                                            "drive_plan.h", "drive_rollout.h", "drive_curriculum.h"};
        std::string out;
        out.reserve(src.size() + 1024);
        std::istringstream iss(src);
        std::string line;
        bool inlined[std::size(kLibHeaders)] = {};
        while (std::getline(iss, line)) {
            if (line.find("#include \"common.h\"") != std::string::npos ||
                line.find("#include \"../shaders/common.h\"") != std::string::npos) {
                out += "// [inlined common.h]\n";
                continue;
            }
            bool handled = false;
            if (!sdir.empty() && line.find("#include") != std::string::npos) {
                for (size_t k = 0; k < std::size(kLibHeaders); ++k) {
                    const std::string hn = kLibHeaders[k];
                    if (line.find("\"" + hn + "\"") != std::string::npos ||
                        line.find("\"shaders/" + hn + "\"") != std::string::npos ||
                        line.find("\"../shaders/" + hn + "\"") != std::string::npos) {
                        handled = true;
                        if (!inlined[k]) {
                            std::string body = read_text_file(sdir + "/" + hn);
                            if (!body.empty()) {
                                // MetalHuman -> xpbd3 -> the shared xpbd primitives.
                                if (hn == "xpbd3.h" || hn == "metalhuman.h")
                                    body = strip_common_include(body, sdir);
                                out += "// [inlined " + hn + "]\n" + body + "\n";
                                inlined[k] = true;
                            } else {
                                out += line + "\n";
                            }
                        }
                        break;
                    }
                }
            }
            if (!handled) {
                out += line;
                out += '\n';
            }
        }
        return out;
    }

    std::string locate_shader_dir() const {
        if (!shader_dir.empty()) return shader_dir;
        std::string edir = exe_dir();
        const std::vector<std::string> candidates = {
            "shaders",
            edir + "/shaders",
            edir + "/../shaders"
        };
        for (const auto& d : candidates) {
            if (!read_text_file(d + "/common.h").empty()) return d;
        }
        return "";
    }

    bool init(bool verbose = false) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "[metalpuffer] FATAL: No Metal device found.\n");
            return false;
        }
        device_name = [device.name UTF8String];
        unified_mem_bytes = static_cast<uint64_t>([NSProcessInfo processInfo].physicalMemory);
        queue = [device newCommandQueue];
        if (!queue) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Failed to create MTLCommandQueue.\n");
            return false;
        }

        shader_dir = locate_shader_dir();

        std::string edir = exe_dir();
        const std::vector<std::string> lib_candidates = {
            "default.metallib",
            edir + "/default.metallib"
        };
        NSError* err = nil;
        for (const auto& cand : lib_candidates) {
            NSString* path = [NSString stringWithUTF8String:cand.c_str()];
            if ([[NSFileManager defaultManager] fileExistsAtPath:path]) {
                NSURL* url = [NSURL fileURLWithPath:path];
                lib_nn = [device newLibraryWithURL:url error:&err];
                if (lib_nn) {
                    lib_env   = lib_nn;
                    lib_opt   = lib_nn;
                    lib_fused  = lib_nn;
                    lib_bf16   = lib_nn;
                    lib_render = lib_nn;
                    loaded_from_metallib = true;
                    break;
                }
            }
        }

        std::string common_src, nn_combined, env_combined, opt_combined, fused_combined, bf16_combined, render_combined;
        if (!shader_dir.empty()) {
            common_src = read_text_file(shader_dir + "/common.h");
            if (!common_src.empty()) {
                nn_combined    = common_src + "\n" + strip_common_include(read_text_file(shader_dir + "/puffernet.metal")) +
                                 "\n" + strip_common_include(read_text_file(shader_dir + "/matmul.metal")) +
                                 "\n" + strip_common_include(read_text_file(shader_dir + "/ppo.metal"));
                env_combined   = common_src + "\n" + strip_common_include(read_text_file(shader_dir + "/envs.metal"));
                opt_combined   = common_src + "\n" + strip_common_include(read_text_file(shader_dir + "/opt.metal")) +
                                 "\n" + strip_common_include(read_text_file(shader_dir + "/muon_split.metal"));
                fused_combined = common_src + "\n" + strip_common_include(read_text_file(shader_dir + "/fused.metal"));
                const std::string bf16_raw = read_text_file(shader_dir + "/bf16.metal");
                if (!bf16_raw.empty()) bf16_combined = common_src + "\n" + strip_common_include(bf16_raw);
                const std::string render_raw = read_text_file(shader_dir + "/render.metal");
                if (!render_raw.empty()) render_combined = common_src + "\n" + strip_common_include(render_raw);
            }
        }

        if (!lib_nn) {
            if (common_src.empty()) {
                std::fprintf(stderr, "[metalpuffer] FATAL: Could not locate default.metallib or shaders/common.h\n");
                return false;
            }

            MTLCompileOptions* opts_nn = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts_nn.mathMode = MTLMathModeFast;
                opts_nn.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
            }
            err = nil;
            lib_nn = [device newLibraryWithSource:[NSString stringWithUTF8String:nn_combined.c_str()]
                                          options:opts_nn
                                            error:&err];
            if (!lib_nn) {
                std::fprintf(stderr, "[metalpuffer] FATAL: NN Metal shader compile failed:\n%s\n",
                             err ? [[err localizedDescription] UTF8String] : "(unknown error)");
                return false;
            }
            if (verbose && err) {
                std::fprintf(stderr, "[metalpuffer] NN shader warnings:\n%s\n",
                             [[err localizedDescription] UTF8String]);
            }

            MTLCompileOptions* opts_env = [[MTLCompileOptions alloc] init];
            use_precise_math(opts_env);
            err = nil;
            lib_env = [device newLibraryWithSource:[NSString stringWithUTF8String:env_combined.c_str()]
                                           options:opts_env
                                             error:&err];
            if (!lib_env) {
                std::fprintf(stderr, "[metalpuffer] FATAL: Env Metal shader compile failed:\n%s\n",
                             err ? [[err localizedDescription] UTF8String] : "(unknown error)");
                return false;
            }
            if (verbose && err) {
                std::fprintf(stderr, "[metalpuffer] Env shader warnings:\n%s\n",
                             [[err localizedDescription] UTF8String]);
            }
        }

        if (!lib_opt) {
            MTLCompileOptions* opts_opt = [[MTLCompileOptions alloc] init];
            if (@available(macOS 14.0, *)) opts_opt.languageVersion = MTLLanguageVersion3_1;
            use_precise_math(opts_opt);
            err = nil;
            lib_opt = [device newLibraryWithSource:[NSString stringWithUTF8String:opt_combined.c_str()]
                                           options:opts_opt
                                             error:&err];
            if (!lib_opt) {
                std::fprintf(stderr, "[metalpuffer] FATAL: optimizer Metal shader compile failed:\n%s\n",
                             err ? [[err localizedDescription] UTF8String] : "(unknown error)");
                return false;
            }
        }

        if (!lib_fused) {
            MTLCompileOptions* opts_fused = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {  // the same math mode as lib_nn: its kernels repeat lib_nn's arithmetic
                opts_fused.mathMode = MTLMathModeFast;
                opts_fused.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
            }
            err = nil;
            lib_fused = [device newLibraryWithSource:[NSString stringWithUTF8String:fused_combined.c_str()]
                                             options:opts_fused
                                               error:&err];
            if (!lib_fused) {
                std::fprintf(stderr, "[metalpuffer] FATAL: fused Metal shader compile failed:\n%s\n",
                             err ? [[err localizedDescription] UTF8String] : "(unknown error)");
                return false;
            }
        }

        if (!lib_bf16 && !bf16_combined.empty()) {
            MTLCompileOptions* opts_bf16 = [[MTLCompileOptions alloc] init];
            if (@available(macOS 14.0, *)) opts_bf16.languageVersion = MTLLanguageVersion3_1;
            if (@available(macOS 15.0, *)) {
                opts_bf16.mathMode = MTLMathModeFast;
                opts_bf16.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
            }
            err = nil;
            lib_bf16 = [device newLibraryWithSource:[NSString stringWithUTF8String:bf16_combined.c_str()]
                                            options:opts_bf16
                                              error:&err];
            if (!lib_bf16 && verbose) {
                std::fprintf(stderr, "[metalpuffer] NOTE: bfloat16 library unavailable on this OS/GPU: %s\n",
                             err ? [[err localizedDescription] UTF8String] : "(unknown error)");
            }
        }

        if (!lib_render && !render_combined.empty()) {
            MTLCompileOptions* opts_render = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts_render.mathMode = MTLMathModeFast;
                opts_render.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
            }
            err = nil;
            lib_render = [device newLibraryWithSource:[NSString stringWithUTF8String:render_combined.c_str()]
                                              options:opts_render
                                                error:&err];
            if (!lib_render) {
                std::fprintf(stderr, "[metalpuffer] FATAL: render Metal shader compile failed:\n%s\n",
                             err ? [[err localizedDescription] UTF8String] : "(unknown error)");
                return false;
            }
        }

        // Persistent MTLBinaryArchive PSO Disk Cache (SHA-256 over GPU + OS + all shader sources).
        const bool use_pso_cache = (std::getenv("MP_NO_PSO_CACHE") == nullptr) && !common_src.empty();
        if (use_pso_cache) {
            CC_SHA256_CTX sha;
            CC_SHA256_Init(&sha);
            auto feed = [&](const std::string& s) {
                const uint64_t len = s.size();
                CC_SHA256_Update(&sha, &len, sizeof(len));
                if (!s.empty()) CC_SHA256_Update(&sha, s.data(), static_cast<CC_LONG>(s.size()));
            };
            const std::string os_ver = [[NSProcessInfo processInfo].operatingSystemVersionString UTF8String];
            feed(device_name);
            feed(os_ver);
            feed(nn_combined);
            feed(env_combined);
            feed(opt_combined);
            feed(fused_combined);
            feed(bf16_combined);
            feed(render_combined);
            unsigned char digest[CC_SHA256_DIGEST_LENGTH];
            CC_SHA256_Final(digest, &sha);
            char hex[25];
            for (int i = 0; i < 12; ++i) std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
            hex[24] = '\0';
            pso_cache_path = std::string("/tmp/metalpuffer_pso_") + hex + ".binarchive";
            NSString* ns_path = [NSString stringWithUTF8String:pso_cache_path.c_str()];
            MTLBinaryArchiveDescriptor* ad = [[MTLBinaryArchiveDescriptor alloc] init];
            if ([[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
                ad.url = [NSURL fileURLWithPath:ns_path];
                NSError* aerr = nil;
                bin_archive = [device newBinaryArchiveWithDescriptor:ad error:&aerr];
                pso_cache_hit = (bin_archive != nil);
            }
            if (!bin_archive) {
                ad.url = nil;
                NSError* aerr = nil;
                bin_archive = [device newBinaryArchiveWithDescriptor:ad error:&aerr];
                pso_cache_hit = false;
            }
        }

        const char* opt_kernels[] = {"muon_step", "adamw_masked_clip_step", "muon_and_adamw_step", "muon_split_begin",
                                     "muon_split_gram", "muon_split_poly", "muon_split_apply", "muon_split_end"};
        const char* fused_kernels[] = {"mingru_fused_rollout_h32_f16", "mingru_fused_rollout_sample_h32_f16",
                                       "mingru_fused_train_fwd_h32_f16", "mingru_fused_train_bwd_h32_f16",
                                       "mingru_fast_train_fwd_h32_f16", "mingru_flash_fwd_heads_h32_f16",
                                       "mingru_fast_train_bwd_layer_h32_f16",
                                       "mingru_flash_bwd_all_h32_f16", "mingru_flash_bwd_all_512_h32_f16",
                                       "mingru_bwd_reduce_all", "mingru_heads_ppo_loss_bwd_h32_f16",
                                       "mingru_heads_ppo_finalize", "mingru_heads_ppo_loss_bwd_hl_h32_f16",
                                       "mingru_heads_ppo_finalize_hl",
                                       "sgm_32x128_dw_db_f16", "sgm_32x128_dw_db_gather_f16",
                                       "cpu_mingru_grad_add", "cpu_mingru_grad_add_and_norm"};
        const char* bf16_kernels[] = {"cast_f32_to_bf16", "adamw_fused_clip_step_bf16",
                                      "mingru_fused_rollout_sample_h32_bf16", "mingru_fast_train_fwd_h32_bf16",
                                      "mingru_fast_train_bwd_layer_h32_bf16", "mingru_flash_bwd_all_h32_bf16",
                                      "mingru_heads_ppo_loss_bwd_h32_bf16",
                                      "sgm_32x128_dw_db_bf16"};
        const char* render_kernels[] = {"mp_live_grid_render", "mp_live_blit_rgba"};

        const char* env_kernels[] = {
            "copy_f32", "copy_f16",
            "env_squared_init", "env_squared_step",
            "env_snake_init", "env_snake_step",
            "env_breakout_init", "env_breakout_step",
            "env_squared_init_f16", "env_squared_step_f16",
            "env_snake_init_f16", "env_snake_step_f16",
            "env_breakout_init_f16", "env_breakout_step_f16",
        };
        const char* nn_kernels[] = {
            "fill_f32",
            "cast_f32_to_f16", "cast_f32_to_f16_trans", "cast_obs_f32_to_f16_pad",
            "norm_obs_f16_to_f16", "norm_obs_f32_to_f32",
            "obs_rms_update_f16", "obs_rms_update_f32",
            "conv2d_3x3_silu_fwd", "conv2d_3x3_silu_fwd_f16",
            "conv2d_3x3_silu_fwd_tiled", "conv2d_3x3_silu_fwd_tiled_f16",
            "conv2d_3x3_silu_sgm_f16", "conv2d_3x3_bwd_dx_sgm_f16", "conv2d_3x3_bwd_dw_db_sgm_f16",
            "silu_bwd_inplace", "silu_bwd_inplace_f16",
            "conv2d_3x3_bwd_dx", "conv2d_3x3_bwd_dx_f16",
            "conv2d_3x3_bwd_dx_tiled", "conv2d_3x3_bwd_dx_tiled_f16",
            "conv2d_3x3_bwd_dw", "conv2d_3x3_bwd_dw_f16",
            "conv2d_3x3_bwd_dw_part", "conv2d_3x3_bwd_dw_part_f16",
            "conv2d_reduce_partials",
            "conv2d_3x3_bwd_db", "conv2d_3x3_bwd_db_f16",
            "pack_conv_flat", "pack_conv_flat_f16",
            "unpack_conv_flat_bwd", "unpack_conv_flat_bwd_f16",
            "im2col_nchw_to_rows", "im2col_nchw_to_rows_f16",
            "im2col_nhwc_to_rows", "im2col_nhwc_to_rows_f16",
            "col2im_nhwc_bwd", "col2im_nhwc_bwd_f16",
            "col2im_nchw_bwd", "col2im_nchw_bwd_f16",
            "pack_conv_nhwc_flat", "pack_conv_nhwc_flat_f16",
            "unpack_conv_nhwc_bwd", "unpack_conv_nhwc_bwd_f16",
            "bias_silu_fwd", "bias_silu_bwd",
            "bias_silu_fwd_f16", "bias_silu_bwd_f16",
            "loop_res_silu_fwd", "loop_res_silu_bwd",
            "loop_res_silu_fwd_f16", "loop_res_silu_bwd_f16",
            "sgm_64x64_bias_silu_f16",
            "sgm_64x64_linear_f16", "sgm_64x64_linear_res_mask_f16", "sgm_64x64_linear_f32out_f16",
            "sgm_64x64_bias_silu_fixed_f16", "sgm_64x64_linear_fixed_f16", "sgm_64x64_dx_fixed_f16", "sgm_64x64_dw_db_fixed_f16",
            "sgm_64x64_dx_f16", "sgm_splitk_dw_db_f16", "sgm_64x64_dw_db_f16", "sgm_splitk_dw_reduce",
            "heads_train_fwd_f16", "heads_train_dx_f16",
            "entity_unpack_obs", "entity_unpack_obs_f16",
            "entity_self_attn_fwd", "entity_self_attn_fwd_f16", "entity_self_attn_fwd_f16_mma",
            "entity_sa_res_add", "entity_sa_res_add_f16",
            "entity_self_attn_bwd", "entity_self_attn_bwd_f16", "entity_self_attn_bwd_f16_mma",
            "entity_mha_fwd", "entity_mha_fwd_f16",
            "entity_mha_bwd", "entity_mha_bwd_f16",
            "entity_repack_dobs", "entity_repack_dobs_f16",
            "entity_live_bits_f16", "entity_live_scan", "entity_live_unpack_f16",
            "entity_mha_fwd_live_f16", "entity_mha_bwd_live_f16",
            "bias_add_inplace", "add_scalar_bias_out",
            "reduce_bias_p1", "reduce_bias_p1_f16", "reduce_bias_p2",
            "mingru_highway_step_fwd", "mingru_highway_step_fwd_f16",
            "mingru_highway_scan_fwd", "mingru_highway_scan_bwd",
            "mingru_highway_scan_fwd_f16", "mingru_highway_scan_bwd_f16",
            "policy_rng_init",
            "heads_sample_rollout_f16", "critic_boot_rollout_f16",
            "heads_sample_rollout_f32", "critic_boot_rollout_f32",
            "sgm_mlp_fused_rollout_h64_f16", "sgm_mlp_fused_rollout_h64_wt_f16", "sgm_mlp_fused_rollout_h64_pin_f16",
            "sgm_mlp_dual_rollout_h64_f16", "sgm_mlp_fused_rollout_h128_f16",
            "gae_compute",
            "gae_compute_clamped",
            "gae_minibatch",
            "gather_minibatch_obs", "gather_minibatch_obs_f16", "gather_minibatch_obs_f32_to_f16",
            "gather_minibatch_scalars", "gather_minibatch_h0", "gather_minibatch_h0_f16",
            "gather_minibatch_masks", "copy_u8",
            "adv_stats_p1", "adv_stats_perm_p1", "adv_stats_p2",
            "flash_ppo_train_h64_f16", "flash_ppo_train_h64_fast_f16", "flash_ppo_train_h64_2tg_f16",
            "flash_ppo_train_h64_k128_2tg_f16", "flash_ppo_train_h64_k128_1tg_f16", "flash_ppo_train_h64_k128_gen_f16",
            "flash_ppo_val_fwd_h64_f16",
            "flash_ppo_train_h128_f16",
            "flash_ppo_reduce", "flash_ppo_reduce_and_norm",
            "rnd_mse_err_and_grad_f16", "rnd_rms_p1", "rnd_rms_p2", "rnd_apply_bonus",
            "td3_actor_explore_f16", "td3_replay_push_f16", "td3_replay_sample_f16",
            "td3_target_sa_pack_f16", "td3_critic_loss_grad_f16",
            "td3_actor_sa_pack_f16", "td3_actor_grad_from_dsa_f16", "td3_polyak_update_f16",
            "ppo_loss_grad_p1", "ppo_loss_grad_p1_f16",
            "bc_loss_grad_p1", "bc_loss_grad_p1_f16",
            "ppo_loss_metrics_finalize",
            "grad_norm_sq_p1", "adamw_fused_clip_step", "adamw_fused_clip_step_f16", "adamw_fused_clip_step_f16_trans",
        };

        auto compile_list = [&](id<MTLLibrary> lib, const char** names, size_t count) -> bool {
            for (size_t i = 0; i < count; ++i) {
                const char* kname = names[i];
                id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kname]];
                if (!fn) {
                    std::fprintf(stderr, "[metalpuffer] FATAL: Missing Metal kernel '%s'\n", kname);
                    return false;
                }
                NSError* perr = nil;
                if (fn.functionConstantsDictionary.count > 0) {
                    // The generic pipeline of a kernel with optional function constants: none set.
                    fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kname]
                                   constantValues:[[MTLFunctionConstantValues alloc] init]
                                            error:&perr];
                    if (!fn) {
                        std::fprintf(stderr, "[metalpuffer] FATAL: Kernel '%s' without function constants: %s\n",
                                     kname, perr ? [[perr localizedDescription] UTF8String] : "");
                        return false;
                    }
                }
                MTLComputePipelineDescriptor* pd = [[MTLComputePipelineDescriptor alloc] init];
                pd.computeFunction = fn;
                if (bin_archive != nil && pso_cache_hit) pd.binaryArchives = @[bin_archive];
                id<MTLComputePipelineState> pso = [device newComputePipelineStateWithDescriptor:pd
                                                                                        options:MTLPipelineOptionNone
                                                                                     reflection:nil
                                                                                          error:&perr];
                if (!pso && bin_archive != nil && pso_cache_hit) {
                    pd.binaryArchives = nil;
                    perr = nil;
                    pso = [device newComputePipelineStateWithDescriptor:pd
                                                                options:MTLPipelineOptionNone
                                                             reflection:nil
                                                                  error:&perr];
                }
                if (!pso) {
                    std::fprintf(stderr, "[metalpuffer] FATAL: Pipeline failed for '%s': %s\n",
                                 kname, perr ? [[perr localizedDescription] UTF8String] : "");
                    return false;
                }
                if (bin_archive != nil && !pso_cache_hit) {
                    [bin_archive addComputePipelineFunctionsWithDescriptor:pd error:nil];
                }
                pipelines[kname] = pso;
            }
            return true;
        };

        if (!compile_list(lib_env, env_kernels, sizeof(env_kernels) / sizeof(env_kernels[0]))) return false;
        if (!compile_list(lib_nn,  nn_kernels,  sizeof(nn_kernels)  / sizeof(nn_kernels[0])))  return false;
        if (!compile_list(lib_opt, opt_kernels, sizeof(opt_kernels) / sizeof(opt_kernels[0]))) return false;
        if (!compile_list(lib_fused, fused_kernels, sizeof(fused_kernels) / sizeof(fused_kernels[0]))) return false;
        if (lib_bf16 && !compile_list(lib_bf16, bf16_kernels, sizeof(bf16_kernels) / sizeof(bf16_kernels[0]))) return false;
        if (lib_render && !compile_list(lib_render, render_kernels, sizeof(render_kernels) / sizeof(render_kernels[0]))) return false;

        if (use_pso_cache && bin_archive != nil && !pso_cache_hit && !pso_cache_path.empty()) {
            const std::string tmp_path = pso_cache_path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
            NSURL* tmp_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_path.c_str()]];
            NSError* serr = nil;
            if ([bin_archive serializeToURL:tmp_url error:&serr]) {
                if (::rename(tmp_path.c_str(), pso_cache_path.c_str()) != 0) ::unlink(tmp_path.c_str());
            } else {
                ::unlink(tmp_path.c_str());
            }
        }
        return true;
    }

    inline id<MTLComputePipelineState> pso(const char* name) const {
        auto it = pipelines.find(name);
        if (it == pipelines.end()) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Unknown pipeline '%s'\n", name);
            std::exit(1);
        }
        return it->second;
    }

    // Pipeline for a network kernel with uint function constants set ({index, value} pairs), compiled on demand.
    // Returns nil, after printing why, if the kernel or its specialization is unavailable.
    id<MTLComputePipelineState> pso_with_uint_constants(
            const char* name, const std::vector<std::pair<uint32_t, uint32_t>>& constants) const {
        if (!lib_nn) return nil;
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        for (const auto& c : constants) {
            const uint32_t v = c.second;
            [cv setConstantValue:&v type:MTLDataTypeUInt atIndex:c.first];
        }
        NSError* err = nil;
        id<MTLFunction> fn = [lib_nn newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:cv error:&err];
        id<MTLComputePipelineState> ps = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (!ps) {
            std::fprintf(stderr, "[metalpuffer] NOTE: specialized '%s' unavailable (%s); using the generic pipeline\n",
                         name, err ? [[err localizedDescription] UTF8String] : "no network library");
        }
        return ps;
    }
};

// ============================================================================
// Drop-in Environment Plugins: C11 Zero-Copy .dylib (ABI v2) & Runtime .metal
// ============================================================================
struct CpuPlugin {
    void*               dl_handle = nullptr;
    MPPluginSpec        raw_spec{};
    mp_plugin_init_fn   fn_init   = nullptr;
    mp_plugin_step_fn   fn_step   = nullptr;
    mp_plugin_close_fn  fn_close  = nullptr;
    mp_plugin_render_fn fn_render = nullptr;
    EnvSpec             env_spec{};

    CpuPlugin() = default;
    CpuPlugin(const CpuPlugin&) = delete;
    CpuPlugin& operator=(const CpuPlugin&) = delete;
    ~CpuPlugin() { unload(); }

    bool load(const std::string& path) {
        unload();
        dl_handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!dl_handle) {
            std::fprintf(stderr, "[metalpuffer] FATAL: dlopen('%s') failed: %s\n", path.c_str(), ::dlerror());
            return false;
        }
        auto fn_spec = reinterpret_cast<mp_plugin_spec_fn>(::dlsym(dl_handle, "mp_plugin_spec"));
        fn_init      = reinterpret_cast<mp_plugin_init_fn>(::dlsym(dl_handle, "mp_plugin_init"));
        fn_step      = reinterpret_cast<mp_plugin_step_fn>(::dlsym(dl_handle, "mp_plugin_step"));
        fn_close     = reinterpret_cast<mp_plugin_close_fn>(::dlsym(dl_handle, "mp_plugin_close"));
        fn_render    = reinterpret_cast<mp_plugin_render_fn>(::dlsym(dl_handle, "mp_plugin_render"));
        if (!fn_spec || !fn_init || !fn_step) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Plugin '%s' must export mp_plugin_spec, mp_plugin_init, mp_plugin_step\n",
                         path.c_str());
            unload();
            return false;
        }
        raw_spec = fn_spec();
        if (raw_spec.abi_version != MP_PLUGIN_ABI_VERSION) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Plugin ABI mismatch (got %u, expected %u)\n",
                         raw_spec.abi_version, MP_PLUGIN_ABI_VERSION);
            unload();
            return false;
        }
        if (raw_spec.obs_dim == 0u || raw_spec.state_bytes_per_agent == 0u) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Plugin obs_dim and state_bytes_per_agent must be > 0\n");
            unload();
            return false;
        }
        ActionSpec as{};
        if (raw_spec.action_type == ACT_DISCRETE) {
            as = ActionSpec::discrete(raw_spec.branch_sizes[0]);
        } else if (raw_spec.action_type == ACT_MULTIDISCRETE) {
            as = ActionSpec::multi_discrete(raw_spec.branch_sizes, raw_spec.action_branches);
        } else if (raw_spec.action_type == ACT_CONTINUOUS) {
            as = ActionSpec::continuous(raw_spec.action_branches, false);
        } else if (raw_spec.action_type == ACT_CONTINUOUS_TANH) {
            as = ActionSpec::continuous(raw_spec.action_branches, true);
        } else {
            std::fprintf(stderr, "[metalpuffer] FATAL: Unknown plugin action_type=%u\n", raw_spec.action_type);
            unload();
            return false;
        }
        std::string verr;
        if (!as.valid(&verr)) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Invalid plugin action space: %s\n", verr.c_str());
            unload();
            return false;
        }

        env_spec.type               = EnvType::PluginCpu;
        env_spec.name               = raw_spec.name ? raw_spec.name : "cpu_plugin";
        env_spec.obs_dim            = raw_spec.obs_dim;
        env_spec.critic_obs_dim     = raw_spec.critic_obs_dim;
        env_spec.act_spec           = as;
        env_spec.state_bytes        = raw_spec.state_bytes_per_agent;
        env_spec.agents_per_env     = std::max(1u, raw_spec.agents_per_env);
        env_spec.has_action_mask    = (raw_spec.has_action_mask != 0u) && !mp_is_continuous(as.action_type);
        env_spec.has_render         = (fn_render != nullptr);
        env_spec.obs_c              = raw_spec.obs_c;
        env_spec.obs_h              = raw_spec.obs_h;
        env_spec.obs_w              = raw_spec.obs_w;
        env_spec.num_custom_metrics = std::min(raw_spec.num_custom_metrics, MAX_CUSTOM_METRICS);
        for (uint32_t k = 0; k < env_spec.num_custom_metrics; ++k) {
            env_spec.custom_metric_names[k] = raw_spec.metric_names[k] ? raw_spec.metric_names[k] : ("m" + std::to_string(k));
        }
        return true;
    }

    void unload() {
        if (dl_handle) {
            ::dlclose(dl_handle);
            dl_handle = nullptr;
        }
        fn_init = nullptr;
        fn_step = nullptr;
        fn_close = nullptr;
        fn_render = nullptr;
    }
};

struct GpuMetalPlugin {
    id<MTLLibrary>              lib        = nil;
    id<MTLComputePipelineState> pso_init   = nil;
    id<MTLComputePipelineState> pso_step   = nil;
    id<MTLComputePipelineState> pso_render = nil;
    std::string                 jit_full_src;
    EnvSpec                     env_spec{};

    bool load(const MetalCtx& ctx, const std::string& path, bool obs_f16) {
        std::string user_src = MetalCtx::read_text_file(path);
        if (user_src.empty()) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Cannot read Metal env plugin '%s'\n", path.c_str());
            return false;
        }

        std::string ename = "gpu_plugin";
        uint32_t obs_dim = 0u;
        uint32_t critic_obs_dim = 0u;
        size_t state_bytes = 0u;
        uint32_t agents_per_env = 1u;
        bool has_mask = false;
        uint32_t obs_c = 0u, obs_h = 0u, obs_w = 0u;
        uint32_t ent_ego = 0u, ent_max = 0u, ent_dim = 0u;
        std::vector<std::string> metric_names;
        std::string act_type_str = "discrete";
        uint32_t act_dim = 0u;
        std::vector<uint32_t> branches;
        bool found_header = false;

        std::istringstream iss(user_src);
        std::string line;
        while (std::getline(iss, line)) {
            size_t pos = line.find("@mp_env");
            if (pos == std::string::npos) continue;
            found_header = true;
            std::istringstream tok_ss(line.substr(pos + 7));
            std::string kv;
            while (tok_ss >> kv) {
                size_t eq = kv.find('=');
                if (eq == std::string::npos) continue;
                std::string k = kv.substr(0, eq);
                std::string v = kv.substr(eq + 1);
                if (k == "name")                ename = v;
                else if (k == "obs_dim")        obs_dim = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
                else if (k == "critic_obs_dim") critic_obs_dim = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
                else if (k == "state_bytes")    state_bytes = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
                else if (k == "agents_per_env") agents_per_env = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
                else if (k == "action_mask")    has_mask = (v == "1" || v == "true");
                else if (k == "action_type")    act_type_str = v;
                else if (k == "action_dim")     act_dim = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
                else if (k == "branches") {
                    std::istringstream bss(v);
                    std::string item;
                    while (std::getline(bss, item, ',')) {
                        if (!item.empty()) branches.push_back(static_cast<uint32_t>(std::strtoul(item.c_str(), nullptr, 10)));
                    }
                } else if (k == "obs_shape") {
                    std::istringstream oss(v);
                    std::string item;
                    std::vector<uint32_t> dims;
                    while (std::getline(oss, item, ',')) {
                        if (!item.empty()) dims.push_back(static_cast<uint32_t>(std::strtoul(item.c_str(), nullptr, 10)));
                    }
                    if (dims.size() == 3) { obs_c = dims[0]; obs_h = dims[1]; obs_w = dims[2]; }
                } else if (k == "entity_obs") {
                    std::istringstream ess(v);
                    std::string item;
                    std::vector<uint32_t> dims;
                    while (std::getline(ess, item, ',')) {
                        if (!item.empty()) dims.push_back(static_cast<uint32_t>(std::strtoul(item.c_str(), nullptr, 10)));
                    }
                    if (dims.size() == 3) { ent_ego = dims[0]; ent_max = dims[1]; ent_dim = dims[2]; }
                } else if (k == "metrics") {
                    std::istringstream mss(v);
                    std::string item;
                    while (std::getline(mss, item, ',')) {
                        if (!item.empty() && metric_names.size() < MAX_CUSTOM_METRICS) metric_names.push_back(item);
                    }
                }
            }
        }

        if (!found_header || obs_dim == 0u || state_bytes == 0u) {
            std::fprintf(stderr,
                "[metalpuffer] FATAL: Metal env plugin '%s' missing header:\n"
                "  // @mp_env name=<id> obs_dim=<N> action_type=discrete|multidiscrete|continuous|continuous_tanh action_dim=<D> state_bytes=<B>\n",
                path.c_str());
            return false;
        }

        ActionSpec as{};
        if (act_type_str == "discrete") {
            as = ActionSpec::discrete(act_dim > 0 ? act_dim : (branches.empty() ? 0u : branches[0]));
        } else if (act_type_str == "multidiscrete") {
            as = ActionSpec::multi_discrete(branches.data(), static_cast<uint32_t>(branches.size()));
        } else if (act_type_str == "continuous") {
            as = ActionSpec::continuous(act_dim, false);
        } else if (act_type_str == "continuous_tanh") {
            as = ActionSpec::continuous(act_dim, true);
        } else {
            std::fprintf(stderr, "[metalpuffer] FATAL: Unknown @mp_env action_type='%s'\n", act_type_str.c_str());
            return false;
        }
        std::string verr;
        if (!as.valid(&verr)) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Invalid @mp_env action space: %s\n", verr.c_str());
            return false;
        }

        std::string sdir = ctx.locate_shader_dir();
        if (sdir.empty()) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Cannot locate shaders/common.h for --env-metal compilation\n");
            return false;
        }
        std::string common_src = MetalCtx::read_text_file(sdir + "/common.h");
        std::string preamble = common_src + "\n"
            "static inline void gpu_record_episode(device EpisodeStatsBuf* stats, float ep_ret, float ep_len) {\n"
            "    if (stats) {\n"
            "        uint32_t slot = atomic_fetch_add_explicit(&stats->write_idx, 1u, memory_order_relaxed) & STATS_RING_MASK;\n"
            "        stats->returns[slot] = ep_ret;\n"
            "        stats->lengths[slot] = ep_len;\n"
            "    }\n"
            "}\n"
            "static inline void gpu_record_episode_m(device EpisodeStatsBuf* stats, float ep_ret, float ep_len,\n"
            "                                        float m0, float m1, float m2, float m3) {\n"
            "    if (stats) {\n"
            "        uint32_t slot = atomic_fetch_add_explicit(&stats->write_idx, 1u, memory_order_relaxed) & STATS_RING_MASK;\n"
            "        stats->returns[slot]    = ep_ret;\n"
            "        stats->lengths[slot]    = ep_len;\n"
            "        stats->metrics[0][slot] = m0;\n"
            "        stats->metrics[1][slot] = m1;\n"
            "        stats->metrics[2][slot] = m2;\n"
            "        stats->metrics[3][slot] = m3;\n"
            "    }\n"
            "}\n";
        if (obs_f16) {
            preamble += "#define MP_OBS_F16 1\n"
                        "typedef half mp_obs_t;\n"
                        "#define MP_OBS_STRIDE(p) ((p).obs_dim_pad)\n"
                        "#define MP_COBS_STRIDE(p) ((p).critic_obs_pad)\n";
        } else {
            preamble += "#define MP_OBS_F16 0\n"
                        "typedef float mp_obs_t;\n"
                        "#define MP_OBS_STRIDE(p) ((p).obs_dim)\n"
                        "#define MP_COBS_STRIDE(p) ((p).critic_obs_dim)\n";
        }
        preamble +=
            "static inline void mp_write_obs(device mp_obs_t* obs_base, uint32_t env_id, constant EnvKernelParams& p, uint32_t idx, float val) {\n"
            "    obs_base[(size_t)env_id * MP_OBS_STRIDE(p) + idx] = (mp_obs_t)val;\n"
            "}\n"
            "static inline void mp_zero_obs_pad(device mp_obs_t* obs_base, uint32_t env_id, constant EnvKernelParams& p) {\n"
            "    for (uint32_t d = p.obs_dim; d < MP_OBS_STRIDE(p); ++d) {\n"
            "        obs_base[(size_t)env_id * MP_OBS_STRIDE(p) + d] = (mp_obs_t)0.0f;\n"
            "    }\n"
            "}\n"
            "static inline void mp_write_cobs(device mp_obs_t* cobs_base, uint32_t env_id, constant EnvKernelParams& p, uint32_t idx, float val) {\n"
            "    if (cobs_base && p.critic_obs_dim > 0u) cobs_base[(size_t)env_id * MP_COBS_STRIDE(p) + idx] = (mp_obs_t)val;\n"
            "}\n"
            "static inline void mp_zero_cobs_pad(device mp_obs_t* cobs_base, uint32_t env_id, constant EnvKernelParams& p) {\n"
            "    if (!cobs_base || p.critic_obs_dim == 0u) return;\n"
            "    for (uint32_t d = p.critic_obs_dim; d < MP_COBS_STRIDE(p); ++d) {\n"
            "        cobs_base[(size_t)env_id * MP_COBS_STRIDE(p) + d] = (mp_obs_t)0.0f;\n"
            "    }\n"
            "}\n"
            "static inline void mp_write_mask(device uint8_t* mask_base, uint32_t env_id, constant EnvKernelParams& p, uint32_t idx, uint8_t legal) {\n"
            "    if (mask_base) mask_base[(size_t)env_id * p.actor_out_dim + idx] = legal;\n"
            "}\n\n";

        std::string full_src = preamble + MetalCtx::strip_common_include(user_src, sdir);
        jit_full_src = full_src;

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        use_precise_math(opts);
        NSError* err = nil;
        lib = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:full_src.c_str()]
                                       options:opts
                                         error:&err];
        if (!lib) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Metal env plugin compile failed (%s):\n%s\n",
                         path.c_str(), err ? [[err localizedDescription] UTF8String] : "(unknown)");
            return false;
        }
        id<MTLFunction> fn_init = [lib newFunctionWithName:@"mp_env_init"];
        id<MTLFunction> fn_step = [lib newFunctionWithName:@"mp_env_step"];
        if (!fn_init || !fn_step) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Metal env plugin '%s' must define kernel void mp_env_init and mp_env_step\n",
                         path.c_str());
            return false;
        }
        err = nil;
        pso_init = [ctx.device newComputePipelineStateWithFunction:fn_init error:&err];
        if (!pso_init) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Pipeline failed for mp_env_init: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "");
            return false;
        }
        err = nil;
        pso_step = [ctx.device newComputePipelineStateWithFunction:fn_step error:&err];
        if (!pso_step) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Pipeline failed for mp_env_step: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "");
            return false;
        }
        id<MTLFunction> fn_render = [lib newFunctionWithName:@"mp_env_render"];
        if (fn_render) {
            err = nil;
            pso_render = [ctx.device newComputePipelineStateWithFunction:fn_render error:&err];
        }

        env_spec.type               = EnvType::PluginGpu;
        env_spec.name               = ename;
        env_spec.obs_dim            = obs_dim;
        env_spec.critic_obs_dim     = critic_obs_dim;
        env_spec.act_spec           = as;
        env_spec.state_bytes        = state_bytes;
        env_spec.agents_per_env     = std::max(1u, agents_per_env);
        env_spec.has_action_mask    = has_mask && !mp_is_continuous(as.action_type);
        env_spec.has_render         = (pso_render != nil);
        env_spec.obs_c              = obs_c;
        env_spec.obs_h              = obs_h;
        env_spec.obs_w              = obs_w;
        env_spec.entity_ego         = ent_ego;
        env_spec.entity_max         = ent_max;
        env_spec.entity_dim         = ent_dim;
        env_spec.num_custom_metrics = static_cast<uint32_t>(metric_names.size());
        for (size_t k = 0; k < metric_names.size(); ++k) env_spec.custom_metric_names[k] = metric_names[k];
        return true;
    }
};

inline void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t total_threads, uint32_t tg = 256u) {
    if (total_threads == 0) return;
    [enc setComputePipelineState:pso];
    uint32_t groups = (total_threads + tg - 1u) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

inline void dispatch_2d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t width, uint32_t height, uint32_t tg_x = 32u, uint32_t tg_y = 8u) {
    if (width == 0 || height == 0) return;
    [enc setComputePipelineState:pso];
    uint32_t gx = (width + tg_x - 1u) / tg_x;
    uint32_t gy = (height + tg_y - 1u) / tg_y;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
}

inline void dispatch_groups(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t num_groups, uint32_t tg = 256u) {
    if (num_groups == 0) return;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(num_groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

inline void dispatch_groups_2d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t gx, uint32_t gy, uint32_t tg_x, uint32_t tg_y) {
    if (gx == 0 || gy == 0) return;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
}

inline void dispatch_groups_3d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tg = 128u) {
    if (gx == 0 || gy == 0 || gz == 0) return;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

// ============================================================================
// Checkpoint Header (v8: ActionSpec + Conv2D + EntityAttn + Symlog + obs_rms + CTDE + Arch)
// ============================================================================
struct CheckpointHeader {
    uint32_t magic;            // 0x4D505546u ("MPUF")
    uint32_t version;          // 8u
    uint32_t obs_dim;
    uint32_t obs_dim_pad;
    uint32_t critic_obs_dim;   // 0 = shared critic, >0 = Asymmetric CTDE privileged critic
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t arch_type;        // ARCH_MINGRU (0) or ARCH_MLP (1)
    uint32_t action_type;
    uint32_t action_branches;
    uint32_t branch_sizes[MAX_ACT_BRANCHES];
    uint32_t actor_out_dim;
    uint32_t use_obs_rms;
    uint32_t use_symlog;
    uint32_t conv_c_in;
    uint32_t conv_h_in;
    uint32_t conv_w_in;
    uint32_t conv_c1;
    uint32_t conv_c2;
    uint32_t entity_ego;
    uint32_t entity_max;
    uint32_t entity_dim;
    uint32_t entity_embed;
    uint32_t entity_heads;
    uint32_t entity_self_attn; // v9+: 1 if entity self-attention transformer layer is enabled
    uint32_t loop_depth;       // v10+: looped-depth iterations per MLP block (1 = unlooped)
    uint32_t reserved_v10;
    uint64_t weights_bytes;
};

// ============================================================================
// PufferNet Interface (FP32/FP16, Conv2D / EntityAttn, MinGRU+Highway / MLP, CTDE, Symlog)
// ============================================================================
class KernelProfiler;

struct LayerWeights {
    Tensor W_blk;  // [3*H, H] for MinGRU+Highway, or [H, H] for MLP
    Tensor b_blk;  // [3*H] for MinGRU+Highway, or [H] for MLP (r = 0 bias when looped)
    Tensor b_loop; // [loop_depth - 1, H] untied loop biases (registered only when is_mlp() && loop_depth > 1)
    Tensor g_loop; // [loop_depth, H]     untied loop residual gates (registered only when is_mlp() && loop_depth > 1)
};

struct PufferNet {
    uint32_t   obs_dim         = 0;
    uint32_t   obs_dim_pad     = 0;
    uint32_t   critic_obs_dim  = 0;
    uint32_t   critic_obs_pad  = 0;
    ConvSpec   conv{};
    EntitySpec entity{};
    uint32_t   enc_in_dim      = 0; // conv/entity enc_in_dim (== obs_dim when plain MLP)
    uint32_t   enc_in_pad      = 0;
    uint32_t   hidden_size     = 0;
    uint32_t   num_layers      = 0;
    uint32_t   loop_depth      = 1;
    uint32_t   arch_type       = ARCH_MINGRU;
    ActionSpec act_spec{};
    uint32_t   actor_out_dim   = 0;
    uint32_t   actor_out_pad   = 0;
    uint32_t   rollout_B       = 0;
    uint32_t   train_T         = 0;
    uint32_t   train_MB        = 0;
    uint32_t   train_N         = 0;
    bool       use_fp16        = true;
    bool       use_bf16        = false;
    bool       has_obs_rms     = false;
    bool       use_symlog      = false;
    bool       hl_gauss        = false;
    bool       rms_norm        = false;
    bool       need_input_grad = false;
    bool       private_arenas  = true;
    // Opt-in per-phase GPU timing of the fp16 rollout body and training passes (MP_PROFILE_KERNELS=1). Null by
    // default, and then every encoder is created exactly as before.
    KernelProfiler* kprof      = nullptr;

    uint32_t critic_bins() const { return hl_gauss ? HL_GAUSS_BINS : 1u; }
    bool has_critic_obs() const { return critic_obs_dim > 0u; }
    bool is_mlp() const { return arch_type == ARCH_MLP; }
    bool is_looped_mlp() const { return is_mlp() && loop_depth > 1u && num_layers > 0u; }
    uint32_t total_mlp_steps() const { return is_mlp() ? (num_layers * loop_depth) : num_layers; }
    uint32_t blk_out_dim() const { return is_mlp() ? hidden_size : (3u * hidden_size); }

    // Static UMA arenas
    Arena weights_arena;
    Arena weights_f16_arena;
    uint32_t w_enc_t_f16_off = 0;  // half offset in weights_f16_arena for W_enc^T [K8, 64] (H=64, L=1 FlashPPO 2-TG/core)
    uint32_t w_blk_t_f16_off = 0;  // half offset in weights_f16_arena for W_blk^T [64, 64]
    Arena grads_arena;
    Arena opt_m_arena;
    Arena opt_v_arena;
    Arena act_arena;
    Arena obs_rms_arena;

    // Master FP32 parameter tensors
    Tensor       W_c1, b_c1, W_c2, b_c2; // registered only when conv.enabled()
    Tensor       W_ent, b_ent, W_sa_qkv, b_sa_qkv, W_sa_out, b_sa_out, W_q, b_q, W_kv, b_kv; // registered only when entity.enabled()
    Tensor       W_enc, b_enc;
    LayerWeights layers[MAX_LAYERS];
    Tensor       W_actor, b_actor;
    Tensor       log_std;
    Tensor       W_c_fc1, b_c_fc1, W_c_fc2, b_c_fc2; // registered only when critic_obs_dim > 0
    Tensor       W_critic, b_critic;

    // FP32 gradient tensors (identical layout in grads_arena)
    Tensor       dW_c1, db_c1, dW_c2, db_c2;
    Tensor       dW_ent, db_ent, dW_sa_qkv, db_sa_qkv, dW_sa_out, db_sa_out, dW_q, db_q, dW_kv, db_kv;
    Tensor       dW_enc, db_enc;
    LayerWeights d_layers[MAX_LAYERS];
    Tensor       dW_actor, db_actor;
    Tensor       d_log_std;
    Tensor       dW_c_fc1, db_c_fc1, dW_c_fc2, db_c_fc2;
    Tensor       dW_critic, db_critic;

    // Online GPU Welford obs_rms state (Actor + optional Privileged Critic)
    Tensor       rms_count, rms_mean, rms_m2, rms_inv_std;
    Tensor       c_rms_count, c_rms_mean, c_rms_m2, c_rms_inv_std;

    // Rollout scratch activations
    bool   conv_use_mps = false;
    // MP_MPS_GEMM=1: the fp16 training passes take the MPS path that fp16 conv nets use, with MPS GEMMs for the
    // layers instead of the SIMD-group kernels, for minibatches of at most kMpsFastRows samples. Off by default.
    bool   mps_train    = false;
    Tensor r_obs_work;   // [rollout_B, obs_dim_pad]
    Tensor r_c_obs_work; // [rollout_B, critic_obs_pad] (CTDE critic only)
    Tensor r_c_u1, r_c_h1, r_c_u2, r_c_h2; // [rollout_B, H] (CTDE critic only)
    Tensor r_c1_out;     // [rollout_B, c1*h1*w1] (conv only)
    Tensor r_c2_out;     // [rollout_B, c2*h2*w2] (conv only)
    Tensor r_ego_in;     // [rollout_B, ego_pad] (entity only)
    Tensor r_ent_in;     // [rollout_B * K, ent_pad] (entity only)
    Tensor r_ent_mask;   // [rollout_B * K] uint8 (entity only)
    Tensor r_ent_u;      // [rollout_B * K, D_m] (entity only, FP32)
    Tensor r_ent_h;      // [rollout_B * K, D_m] (entity only: E_0)
    Tensor r_sa_qkv;     // [rollout_B * K, 3 * D_m] (entity self-attn)
    Tensor r_sa_ctx;     // [rollout_B * K, D_m] (entity self-attn)
    Tensor r_sa_out;     // [rollout_B * K, D_m] (entity self-attn)
    Tensor r_ent_h1;     // [rollout_B * K, D_m] (entity self-attn: E_1)
    Tensor r_q_raw;      // [rollout_B, D_m] (entity only)
    Tensor r_kv_raw;     // [rollout_B * K, 2 * D_m] (entity only)
    Tensor r_enc_in;     // [rollout_B, enc_in_pad] (conv or entity)
    Tensor r_enc_pre;    // [rollout_B, H]
    Tensor r_buf_a;      // [rollout_B, H]
    Tensor r_buf_b;      // [rollout_B, H]
    Tensor r_blk_proj;   // [rollout_B, 3*H]

    // Training activations & backward scratch
    Tensor t_obs;                         // [train_N, obs_dim_pad]
    Tensor t_c_obs;                       // [train_N, critic_obs_pad] (CTDE critic only)
    Tensor t_c_u1, t_c_h1, t_c_u2, t_c_h2;// [train_N, H] (CTDE critic only)
    Tensor t_d_c_u2, t_d_c_u1, t_d_c_obs; // CTDE critic backward scratch
    Tensor t_conv_col;                    // max(N*h1*w1*k1_pad, N*h2*w2*k2_pad) (MPS Conv2D)
    Tensor t_c1_pre, t_c1_out;            // [train_N, c1*h1*w1] (conv only)
    Tensor t_c2_pre, t_c2_out;            // [train_N, c2*h2*w2] (conv only)
    Tensor t_ego_in;                      // [train_N, ego_pad] (entity only)
    Tensor t_ent_in;                      // [train_N * K, ent_pad] (entity only)
    Tensor t_ent_mask;                    // [train_N * K] uint8 (entity only)
    Tensor t_ent_u;                       // [train_N * K, D_m] (entity only)
    Tensor t_ent_h;                       // [train_N * K, D_m] (entity only: E_0)
    Tensor t_sa_qkv;                      // [train_N * K, 3 * D_m] (entity self-attn)
    Tensor t_sa_ctx;                      // [train_N * K, D_m] (entity self-attn)
    Tensor t_sa_out;                      // [train_N * K, D_m] (entity self-attn)
    Tensor t_ent_h1;                      // [train_N * K, D_m] (entity self-attn: E_1)
    Tensor t_d_sa_ctx;                    // [train_N * K, D_m] (entity self-attn bwd)
    Tensor t_d_sa_qkv;                    // [train_N * K, 3 * D_m] (entity self-attn bwd)
    Tensor t_q_raw;                       // [train_N, D_m] (entity only)
    Tensor t_kv_raw;                      // [train_N * K, 2 * D_m] (entity only)
    Tensor t_d_q;                         // [train_N, D_m] (entity bwd)
    Tensor t_d_kv;                        // [train_N * K, 2 * D_m] (entity bwd)
    Tensor t_d_ent_h;                     // [train_N * K, D_m] (entity bwd)
    Tensor t_d_ent_u;                     // [train_N * K, D_m] (entity bwd)
    Tensor t_d_ego_q;                     // [train_N, ego_pad] (entity input grad)
    Tensor t_d_ent_in;                    // [train_N * K, ent_pad] (entity input grad)
    Tensor t_enc_in;                      // [train_N, enc_in_pad] (conv or entity)
    Tensor t_h0[MAX_LAYERS];              // [train_MB, H]
    Tensor t_h0_all;                      // [L, train_MB, H]
    Tensor t_enc_u;                       // [train_N, H]
    Tensor t_layer_in[MAX_LOOP_STEPS + 1];// [train_N, H]
    Tensor t_blk_proj[MAX_LOOP_STEPS];    // [train_N, 3*H or H]
    Tensor t_mg_out[MAX_LAYERS];          // [train_N, H]
    Tensor t_logits;                      // [train_N, actor_out_dim] (FP32)
    Tensor t_values;                      // [train_N, 1]             (FP32)

    Tensor t_d_logits;
    Tensor t_d_values;
    Tensor t_d_cur;
    Tensor t_d_prev;
    Tensor t_d_blk_proj;
    Tensor t_db_seq;
    Tensor t_db_partials;
    Tensor t_dw_partials;                 // [2097152] FP32 Split-K dW partials (FP16 training only)
    Tensor t_db_sk_partials;              // [128, max_db_M] FP32 Split-K db partials (FP16 training only)
    Tensor t_d_h0_all;
    Tensor t_d_enc_u;
    Tensor t_d_enc_in;                    // [train_N, enc_in_pad] (conv only)
    Tensor t_d_c2;                        // [train_N, c2*h2*w2] (conv only, in-place)
    Tensor t_d_c1;                        // [train_N, c1*h1*w1] (conv only, in-place)
    Tensor t_conv_dw_part;                // [64, max_w_elems] (conv tiled bwd_dw partials)
    Tensor t_conv_db_part;                // [64, max_b_elems] (conv tiled bwd_db partials)
    Tensor t_d_obs;                       // [train_N, obs_dim_pad] (need_input_grad only)

    // Pre-allocated MPSMatrix views & ops
    MPSMatrix* m_W_c1     = nil;
    MPSMatrix* m_W_c2     = nil;
    MPSMatrix* m_dW_c1    = nil;
    MPSMatrix* m_dW_c2    = nil;
    MPSMatrix* m_W_ent    = nil;
    MPSMatrix* m_W_sa_qkv = nil;
    MPSMatrix* m_W_sa_out = nil;
    MPSMatrix* m_W_q      = nil;
    MPSMatrix* m_W_kv     = nil;
    MPSMatrix* m_dW_ent   = nil;
    MPSMatrix* m_dW_sa_qkv = nil;
    MPSMatrix* m_dW_sa_out = nil;
    MPSMatrix* m_dW_q     = nil;
    MPSMatrix* m_dW_kv    = nil;
    MPSMatrix* m_W_enc    = nil;
    MPSMatrix* m_W_blk[MAX_LAYERS] = {};
    MPSMatrix* m_W_actor  = nil;
    MPSMatrix* m_W_c_fc1  = nil;
    MPSMatrix* m_W_c_fc2  = nil;
    MPSMatrix* m_W_critic = nil;

    MPSMatrix* m_dW_enc    = nil;
    MPSMatrix* m_dW_blk[MAX_LAYERS] = {};
    MPSMatrix* m_dW_actor  = nil;
    MPSMatrix* m_dW_c_fc1  = nil;
    MPSMatrix* m_dW_c_fc2  = nil;
    MPSMatrix* m_dW_critic = nil;

    MPSMatrixMultiplication* gemm_r_ent    = nil;
    MPSMatrixMultiplication* gemm_r_sa_qkv = nil;
    MPSMatrixMultiplication* gemm_r_sa_out = nil;
    MPSMatrixMultiplication* gemm_r_q      = nil;
    MPSMatrixMultiplication* gemm_r_kv     = nil;
    MPSMatrixMultiplication* gemm_r_enc    = nil;
    MPSMatrixMultiplication* gemm_r_blk    = nil;
    MPSMatrixMultiplication* gemm_r_c_fc1  = nil;
    MPSMatrixMultiplication* gemm_r_c_fc2  = nil;

    MPSMatrix* m_r_obs_work   = nil;
    MPSMatrix* m_r_c_obs_work = nil;
    MPSMatrix* m_r_c_u1       = nil;
    MPSMatrix* m_r_c_h1       = nil;
    MPSMatrix* m_r_c_u2       = nil;
    MPSMatrix* m_r_c_h2       = nil;
    MPSMatrix* m_r_ego_in     = nil;
    MPSMatrix* m_r_ent_in     = nil;
    MPSMatrix* m_r_ent_u      = nil;
    MPSMatrix* m_r_ent_h      = nil;
    MPSMatrix* m_r_sa_qkv     = nil;
    MPSMatrix* m_r_sa_ctx     = nil;
    MPSMatrix* m_r_sa_out     = nil;
    MPSMatrix* m_r_ent_h1     = nil;
    MPSMatrix* m_r_q_raw      = nil;
    MPSMatrix* m_r_kv_raw     = nil;
    MPSMatrix* m_r_enc_in     = nil;
    MPSMatrix* m_r_enc_pre    = nil;
    MPSMatrix* m_r_buf_a      = nil;
    MPSMatrix* m_r_buf_b      = nil;
    MPSMatrix* m_r_blk_proj   = nil;

    MPSMatrixMultiplication* gemm_t_ent_fwd       = nil;
    MPSMatrixMultiplication* gemm_t_sa_qkv_fwd    = nil;
    MPSMatrixMultiplication* gemm_t_sa_out_fwd    = nil;
    MPSMatrixMultiplication* gemm_t_sa_out_dW     = nil;
    MPSMatrixMultiplication* gemm_t_sa_out_dX     = nil;
    MPSMatrixMultiplication* gemm_t_sa_qkv_dW     = nil;
    MPSMatrixMultiplication* gemm_t_sa_qkv_dX_acc = nil;
    MPSMatrixMultiplication* gemm_t_q_fwd         = nil;
    MPSMatrixMultiplication* gemm_t_kv_fwd        = nil;
    MPSMatrixMultiplication* gemm_t_q_dW          = nil;
    MPSMatrixMultiplication* gemm_t_q_dX          = nil;
    MPSMatrixMultiplication* gemm_t_kv_dW         = nil;
    MPSMatrixMultiplication* gemm_t_kv_dX_acc     = nil;
    MPSMatrixMultiplication* gemm_t_ent_dW        = nil;
    MPSMatrixMultiplication* gemm_t_ent_dX        = nil;
    MPSMatrixMultiplication* gemm_t_c1_fwd        = nil;
    MPSMatrixMultiplication* gemm_t_c2_fwd        = nil;
    MPSMatrixMultiplication* gemm_t_c2_dW         = nil;
    MPSMatrixMultiplication* gemm_t_c2_dX         = nil;
    MPSMatrixMultiplication* gemm_t_c1_dW         = nil;
    MPSMatrixMultiplication* gemm_t_c1_dX         = nil;
    MPSMatrixMultiplication* gemm_t_enc_fwd       = nil;
    MPSMatrixMultiplication* gemm_t_blk_fwd       = nil;
    MPSMatrixMultiplication* gemm_t_actor_fwd     = nil;
    MPSMatrixMultiplication* gemm_t_c_fc1_fwd     = nil;
    MPSMatrixMultiplication* gemm_t_c_fc2_fwd     = nil;
    MPSMatrixMultiplication* gemm_t_critic_fwd    = nil;

    MPSMatrixMultiplication* gemm_t_actor_dW      = nil;
    MPSMatrixMultiplication* gemm_t_actor_dX      = nil;
    MPSMatrixMultiplication* gemm_t_critic_dW     = nil;
    MPSMatrixMultiplication* gemm_t_critic_dX_acc = nil;
    MPSMatrixMultiplication* gemm_t_critic_dX_ctde = nil;
    MPSMatrixMultiplication* gemm_t_c_fc2_dW      = nil;
    MPSMatrixMultiplication* gemm_t_c_fc2_dX      = nil;
    MPSMatrixMultiplication* gemm_t_c_fc1_dW      = nil;
    MPSMatrixMultiplication* gemm_t_c_fc1_dX      = nil;
    MPSMatrixMultiplication* gemm_t_blk_dW        = nil;
    MPSMatrixMultiplication* gemm_t_blk_dW_acc    = nil;
    MPSMatrixMultiplication* gemm_t_blk_dX_acc    = nil;
    MPSMatrixMultiplication* gemm_t_enc_dW        = nil;
    MPSMatrixMultiplication* gemm_t_enc_dX        = nil;

    MPSMatrix* m_t_col1       = nil;
    MPSMatrix* m_t_col2       = nil;
    MPSMatrix* m_t_c1_pre     = nil;
    MPSMatrix* m_t_c2_pre     = nil;
    MPSMatrix* m_t_d_c1       = nil;
    MPSMatrix* m_t_d_c2       = nil;
    MPSMatrix* m_t_ego_in     = nil;
    MPSMatrix* m_t_ent_in     = nil;
    MPSMatrix* m_t_ent_u      = nil;
    MPSMatrix* m_t_ent_h      = nil;
    MPSMatrix* m_t_sa_qkv     = nil;
    MPSMatrix* m_t_sa_ctx     = nil;
    MPSMatrix* m_t_sa_out     = nil;
    MPSMatrix* m_t_ent_h1     = nil;
    MPSMatrix* m_t_d_sa_ctx   = nil;
    MPSMatrix* m_t_d_sa_qkv   = nil;
    MPSMatrix* m_t_q_raw      = nil;
    MPSMatrix* m_t_kv_raw     = nil;
    MPSMatrix* m_t_d_q        = nil;
    MPSMatrix* m_t_d_kv       = nil;
    MPSMatrix* m_t_d_ent_h    = nil;
    MPSMatrix* m_t_d_ent_u    = nil;
    MPSMatrix* m_t_d_ego_q    = nil;
    MPSMatrix* m_t_d_ent_in   = nil;
    MPSMatrix* m_t_obs        = nil;
    MPSMatrix* m_t_c_obs      = nil;
    MPSMatrix* m_t_c_u1       = nil;
    MPSMatrix* m_t_c_h1       = nil;
    MPSMatrix* m_t_c_u2       = nil;
    MPSMatrix* m_t_c_h2       = nil;
    MPSMatrix* m_t_d_c_u2     = nil;
    MPSMatrix* m_t_d_c_u1     = nil;
    MPSMatrix* m_t_d_c_obs    = nil;
    MPSMatrix* m_t_enc_in     = nil;
    MPSMatrix* m_t_enc_u      = nil;
    MPSMatrix* m_t_layer_in[MAX_LOOP_STEPS + 1] = {};
    MPSMatrix* m_t_blk_proj[MAX_LOOP_STEPS]     = {};
    MPSMatrix* m_t_logits     = nil;
    MPSMatrix* m_t_values     = nil;
    MPSMatrix* m_t_d_logits   = nil;
    MPSMatrix* m_t_d_values   = nil;
    MPSMatrix* m_t_d_cur      = nil;
    MPSMatrix* m_t_d_prev     = nil;
    MPSMatrix* m_t_d_blk_proj = nil;
    MPSMatrix* m_t_d_enc_u    = nil;
    MPSMatrix* m_t_d_enc_in   = nil;
    MPSMatrix* m_t_d_obs      = nil;

    // Cached PSOs
    id<MTLComputePipelineState> pso_cast_f32_to_f16       = nil;
    id<MTLComputePipelineState> pso_cast_f32_to_f16_trans = nil;
    id<MTLComputePipelineState> pso_cast_obs           = nil;
    id<MTLComputePipelineState> pso_norm_obs_f16       = nil;
    id<MTLComputePipelineState> pso_norm_obs_f32       = nil;
    id<MTLComputePipelineState> pso_obs_rms_f16        = nil;
    id<MTLComputePipelineState> pso_obs_rms_f32        = nil;
    id<MTLComputePipelineState> pso_conv_fwd           = nil;
    id<MTLComputePipelineState> pso_conv_fwd_tiled     = nil;
    id<MTLComputePipelineState> pso_conv_fwd_sgm       = nil;
    id<MTLComputePipelineState> pso_silu_bwd_inplace   = nil;
    id<MTLComputePipelineState> pso_conv_bwd_dx        = nil;
    id<MTLComputePipelineState> pso_conv_bwd_dx_tiled  = nil;
    id<MTLComputePipelineState> pso_conv_bwd_dx_sgm    = nil;
    id<MTLComputePipelineState> pso_conv_bwd_dw        = nil;
    id<MTLComputePipelineState> pso_conv_bwd_dw_part   = nil;
    id<MTLComputePipelineState> pso_conv_bwd_dw_sgm    = nil;
    id<MTLComputePipelineState> pso_conv_reduce_part   = nil;
    id<MTLComputePipelineState> pso_conv_bwd_db        = nil;
    id<MTLComputePipelineState> pso_pack_conv_flat     = nil;
    id<MTLComputePipelineState> pso_unpack_conv_bwd    = nil;
    id<MTLComputePipelineState> pso_im2col_nchw        = nil;
    id<MTLComputePipelineState> pso_im2col_nhwc        = nil;
    id<MTLComputePipelineState> pso_col2im_nhwc        = nil;
    id<MTLComputePipelineState> pso_col2im_nchw        = nil;
    id<MTLComputePipelineState> pso_pack_conv_nhwc     = nil;
    id<MTLComputePipelineState> pso_unpack_conv_nhwc   = nil;
    id<MTLComputePipelineState> pso_bias_silu_fwd      = nil;
    id<MTLComputePipelineState> pso_bias_silu_bwd      = nil;
    id<MTLComputePipelineState> pso_loop_res_fwd       = nil;
    id<MTLComputePipelineState> pso_loop_res_bwd       = nil;
    id<MTLComputePipelineState> pso_sgm_bias_silu      = nil;
    id<MTLComputePipelineState> pso_sgm_linear         = nil;
    id<MTLComputePipelineState> pso_sgm_lin_res_mask   = nil;
    id<MTLComputePipelineState> pso_sgm_linear_f32     = nil;
    id<MTLComputePipelineState> pso_sgm_dx             = nil;
    id<MTLComputePipelineState> pso_sgm_dw_db          = nil;
    id<MTLComputePipelineState> pso_sgm_dw_db64        = nil;
    id<MTLComputePipelineState> pso_sgm_dw_red         = nil;
    id<MTLComputePipelineState> pso_heads_train_fwd    = nil;
    id<MTLComputePipelineState> pso_heads_train_dx     = nil;
    id<MTLComputePipelineState> pso_ent_unpack         = nil;
    id<MTLComputePipelineState> pso_ent_sa_fwd         = nil;
    id<MTLComputePipelineState> pso_ent_sa_res         = nil;
    id<MTLComputePipelineState> pso_ent_sa_bwd         = nil;
    id<MTLComputePipelineState> pso_ent_mha_fwd        = nil;
    id<MTLComputePipelineState> pso_ent_mha_bwd        = nil;
    id<MTLComputePipelineState> pso_ent_repack_dobs    = nil;
    id<MTLComputePipelineState> pso_ent_live_bits      = nil;
    id<MTLComputePipelineState> pso_ent_live_scan      = nil;
    id<MTLComputePipelineState> pso_ent_live_unpack    = nil;
    id<MTLComputePipelineState> pso_ent_mha_fwd_live   = nil;
    id<MTLComputePipelineState> pso_ent_mha_bwd_live   = nil;
    id<MTLBuffer>               ent_live_args          = nil;   // LiveArgs of training, then of the rollout; nil when every slot is used
    id<MTLComputePipelineState> pso_bias_add           = nil;
    id<MTLComputePipelineState> pso_reduce_bias_p1     = nil;
    id<MTLComputePipelineState> pso_reduce_bias_p1_f32 = nil;
    id<MTLComputePipelineState> pso_reduce_bias_p2     = nil;
    id<MTLComputePipelineState> pso_blk_step_fwd       = nil;
    id<MTLComputePipelineState> pso_blk_scan_fwd       = nil;
    id<MTLComputePipelineState> pso_blk_scan_bwd       = nil;
    id<MTLComputePipelineState> pso_heads_sample       = nil;
    id<MTLComputePipelineState> pso_critic_boot        = nil;
    id<MTLComputePipelineState> pso_mlp_fused_h64      = nil;
    id<MTLComputePipelineState> pso_mlp_fused_h64_spec = nil;
    id<MTLComputePipelineState> pso_mlp_fused_h64_boot = nil;
    id<MTLComputePipelineState> pso_mlp_dual_h64       = nil;
    id<MTLComputePipelineState> pso_mlp_dual_h64_spec  = nil;
    id<MTLComputePipelineState> pso_mlp_fused_h128     = nil;
    id<MTLComputePipelineState> pso_mingru_fused_h32    = nil;
    id<MTLComputePipelineState> pso_mingru_fused_sample = nil;
    id<MTLComputePipelineState> pso_mingru_fused_fwd    = nil;
    id<MTLComputePipelineState> pso_mingru_fused_bwd    = nil;
    id<MTLComputePipelineState> pso_mingru_fast_fwd          = nil;
    id<MTLComputePipelineState> pso_mingru_flash_fwd_heads   = nil;
    id<MTLComputePipelineState> pso_mingru_fast_bwd_all      = nil;
    id<MTLComputePipelineState> pso_mingru_fast_bwd_all_512  = nil;
    id<MTLComputePipelineState> pso_mingru_bwd_red_all       = nil;
    id<MTLComputePipelineState> pso_mingru_heads_loss_bwd    = nil;
    id<MTLComputePipelineState> pso_mingru_heads_finalize    = nil;
    id<MTLComputePipelineState> pso_mingru_heads_loss_bwd_hl = nil;
    id<MTLComputePipelineState> pso_mingru_heads_finalize_hl = nil;
    id<MTLComputePipelineState> pso_sgm_dw_db_32x128         = nil;
    id<MTLComputePipelineState> pso_sgm_dw_db_32x128_gather  = nil;

    void init(
        const MetalCtx& ctx,
        uint32_t obs_dim_,
        uint32_t hidden_size_,
        uint32_t num_layers_,
        const ActionSpec& act_spec_,
        uint32_t rollout_B_,
        uint32_t train_T_,
        uint32_t train_MB_,
        uint64_t seed,
        bool use_fp16_ = true,
        bool need_input_grad_ = false,
        const ConvSpec& conv_spec_ = ConvSpec{},
        bool use_symlog_ = false,
        uint32_t critic_obs_dim_ = 0u,
        uint32_t arch_type_ = ARCH_MINGRU,
        bool private_arenas_ = true,
        const EntitySpec& entity_spec_ = EntitySpec{},
        uint32_t loop_depth_ = 1u,
        bool hl_gauss_ = false
    );

    void init_weights_orthogonal(uint64_t seed);
    bool init_weights_uniform(uint64_t seed);
    bool muon_matrices(MuonScope scope, std::vector<MuonMat>* out) const;
    void encode_fused_train_fwd(id<MTLComputeCommandEncoder> enc, const Tensor& mb_dones, bool do_critic = false) const;
    void encode_fused_train_bwd(id<MTLComputeCommandEncoder> enc, uint32_t layer, const Tensor& dy, const Tensor& out,
                                const Tensor& mb_dones, float scale) const;
    void sync_weights_to_fp16(const MetalCtx& ctx) const;
    void encode_sync_weights_to_fp16(id<MTLComputeCommandEncoder> enc) const;
    bool enable_bf16(const MetalCtx& ctx);

    void encode_obs_rms_update(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> obs_buf, size_t obs_offset,
        uint32_t N, bool obs_is_f16
    ) const;

    void encode_c_obs_rms_update(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> c_obs_buf, size_t c_obs_offset,
        uint32_t N, bool obs_is_f16
    ) const;

    const Tensor* encode_rollout_body(
        id<MTLCommandBuffer> cmd,
        id<MTLBuffer> obs_buf, size_t obs_offset, uint32_t obs_row_stride,
        MPSMatrix* obs_mat,
        id<MTLBuffer> done_buf, size_t done_offset,
        id<MTLBuffer> h_in_buf, size_t h_in_base_offset, size_t h_layer_stride_bytes,
        id<MTLBuffer> h_out_buf, size_t h_out_base_offset
    ) const;

    // Ultra-fast single-encoder MLP rollout body (uses fused sgm_64x64_bias_silu_f16, ZERO MPS encoder switches!)
    const Tensor* encode_rollout_mlp_in_enc(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> obs_buf, size_t obs_offset
    ) const;

    // SRAM-Pinned "Zero-DRAM Mega-Kernel" MLP Rollout (H=64 or H=128): inline obs_rms + Enc + L*R*MLP + Heads + Sample/Boot in ONE kernel!
    bool can_fused_mlp_rollout() const {
        return use_fp16 && is_mlp() && !conv.enabled() && !entity.enabled() &&
               (hidden_size == 64u || hidden_size == 128u) &&
               num_layers <= MAX_LAYERS && loop_depth >= 1u && loop_depth <= MAX_LOOP_DEPTH;
    }

    // --fused-rollout: the rollout's policy body as one dispatch (shaders/fused.metal).
    bool fused_rollout = false;
    bool can_fuse_rollout() const {
        return use_fp16 && arch_type == ARCH_MINGRU && hidden_size == 32u && num_layers <= MAX_LAYERS &&
               !conv.enabled() && !entity.enabled() && (W_enc.shape[1] % 8u) == 0u;
    }

    // --fused-train-fwd: the training forward up to the heads as one dispatch (shaders/fused.metal).
    bool fused_train_fwd = false;
    mutable uint32_t fused_dispatches = 0;  // how many fused training kernels were encoded; read by the checks
    bool can_fuse_train_fwd() const {
        return can_fuse_rollout() && !mps_train && (train_T == 8u || train_T == 16u || train_T == 32u || train_T == 64u);
    }

    // --fused-gather: the fused training forward reads each minibatch row's observation from the rollout's storage
    // through the minibatch's permutation, and writes the copy in t_obs that the encoder's backward pass reads. The
    // separate gather of observations is then not dispatched. The trainer sets the source before it encodes a
    // minibatch's forward pass and clears it after; with no source the kernel reads t_obs as before.
    struct ObsSource {
        id<MTLBuffer> obs         = nil;  // [steps, envs, K] halves, rows in the rollout's order
        size_t        obs_offset  = 0;
        id<MTLBuffer> perm        = nil;  // the minibatch's environment for each of its sequences, uint32
        size_t        perm_offset = 0;
        uint32_t      envs        = 0;
    };
    ObsSource fused_obs_source;

    struct GaeSource {
        id<MTLBuffer> rewards        = nil;
        size_t        rewards_offset = 0;
        id<MTLBuffer> adv            = nil;
        size_t        adv_offset     = 0;
        id<MTLBuffer> ret            = nil;
        size_t        ret_offset     = 0;
        id<MTLBuffer> perm           = nil;
        size_t        perm_offset    = 0;
        uint32_t      src_envs       = 0;
        bool          contiguous     = false;
        bool          clamp_rewards  = false;
        float         gamma          = 0.99f;
        float         gae_lambda     = 0.95f;
    };
    GaeSource fused_gae_source;

    struct ZeroGatherSource {
        id<MTLBuffer> obs          = nil;
        size_t        obs_offset   = 0;
        id<MTLBuffer> dones        = nil;
        size_t        dones_offset = 0;
        id<MTLBuffer> h0           = nil;
        size_t        h0_offset    = 0;
        id<MTLBuffer> perm         = nil;
        size_t        perm_offset  = 0;
        uint32_t      src_envs     = 0;
        bool          contiguous   = false;
    };
    ZeroGatherSource fused_zero_gather;

    void encode_flash_fwd_heads_ppo(
        id<MTLComputeCommandEncoder> enc,
        const Tensor& sl_dones,
        const Tensor& sl_rewards,
        const Tensor& sl_h0,
        const Tensor& sl_actions,
        const Tensor& sl_logprobs,
        const Tensor& sl_values,
        const Tensor& sl_masks,
        const Tensor& sl_adv,
        const Tensor& sl_ret,
        id<MTLBuffer> metrics_buf,
        size_t metrics_off,
        const PpoLossParams& pp,
        bool gae_recompute,
        bool clamp_rewards,
        float gamma,
        float gae_lambda
    ) const;

    // --fused-train-bwd: each MinGRU + highway layer's backward pass as one dispatch (shaders/fused.metal).
    bool fused_train_bwd = false;
    bool fused_bwd_keep_d_proj = false;  // the checks set it: the kernel then also writes t_d_blk_proj
    bool can_fuse_train_bwd() const { return can_fuse_train_fwd(); }

    // --fused-scan: 256-thread parallel affine fwd + 4-layer persistent transcendental-free bwd.
    bool fused_scan = false;
    bool can_fuse_fast_scan() const { return can_fuse_train_fwd() && num_layers >= 1u && num_layers <= 4u; }
    void encode_fast_train_fwd(id<MTLComputeCommandEncoder> enc, const Tensor& mb_dones, bool store_gates,
                               bool do_critic = false, bool tile_top_x = false) const;
    void encode_fast_train_bwd_all(id<MTLComputeCommandEncoder> enc, const Tensor& mb_dones, float scale,
                                   bool gates_stored, bool dy_tiled = false) const;

    // --fused-heads: inline critic in fused forward + single-pass actor/PPO-loss/head-backward.
    bool fused_heads = false;
    mutable uint32_t active_train_mb = 0;  // >0 when UMA CPU+SME2 co-trains [active_train_mb, train_MB)
    mutable uint32_t active_eff_n    = 0;  // >0 when deferred Lag slice adjusts minibatch denominator
    uint32_t cur_train_mb() const { return (active_train_mb > 0u) ? active_train_mb : train_MB; }
    uint32_t cur_train_n() const  { return train_T * cur_train_mb(); }
    uint32_t eff_train_n() const  { return (active_eff_n > 0u) ? active_eff_n : train_N; }
    bool can_fuse_heads() const {
        return can_fuse_train_fwd() && !has_critic_obs() && !mp_is_continuous(act_spec.action_type) &&
               actor_out_dim >= 1u && actor_out_dim <= 8u;
    }
    bool can_single_enc_train() const { return use_fp16 && !(conv.enabled() && conv_use_mps) && !mps_train; }
    void encode_fused_heads_ppo_loss_bwd(
        id<MTLComputeCommandEncoder> enc,
        const Tensor& u_actions, const Tensor& u_logprobs, const Tensor& u_values,
        const Tensor& u_adv, const Tensor& u_ret, const Tensor& u_masks,
        id<MTLBuffer> metrics_buf, size_t metrics_off,
        const PpoLossParams& pp, bool write_logits = false
    ) const;

    // "FlashPPO" SRAM-Fused Training Mega-Kernel eligibility (H=64 K<=128 / H=128 K<=64, L=1, R=1..4, O<=12, shared critic)
    bool can_flash_ppo() const {
        const uint32_t max_k = (hidden_size == 64u) ? 128u : 64u;
        return use_fp16 && is_mlp() && !conv.enabled() && !entity.enabled() && !has_critic_obs() &&
               (hidden_size == 64u || hidden_size == 128u) && num_layers == 1u &&
               loop_depth >= 1u && loop_depth <= MAX_LOOP_DEPTH &&
               obs_dim_pad <= max_k && actor_out_dim <= 12u;
    }
    const char* flash_ppo_kernel() const { return (hidden_size == 128u) ? "flash_ppo_train_h128_f16" : "flash_ppo_train_h64_f16"; }
    uint32_t    flash_ppo_threads() const { return (hidden_size == 128u) ? 512u : 256u; }

    // Zero-copy GPU-resident self-play opponent pool overrides (binds slot directly without CPU memcpy or opp_sync).
    id<MTLBuffer> ext_w_f16_buf    = nil;
    size_t        ext_w_f16_off    = 0;
    id<MTLBuffer> ext_w_f32_buf    = nil;
    size_t        ext_w_f32_off    = 0;
    id<MTLBuffer> ext_rms_buf      = nil;
    size_t        ext_rms_mean_off = 0;
    size_t        ext_rms_inv_off  = 0;
    bool has_external_weights() const { return ext_w_f16_buf != nil; }
    void bind_external_weights(id<MTLBuffer> wf16, size_t wf16_off, id<MTLBuffer> wf32, size_t wf32_off,
                               id<MTLBuffer> rbuf, size_t rmean_off, size_t rinv_off, bool use_obs_rms) {
        ext_w_f16_buf    = wf16;
        ext_w_f16_off    = wf16_off;
        ext_w_f32_buf    = wf32;
        ext_w_f32_off    = wf32_off;
        ext_rms_buf      = rbuf;
        ext_rms_mean_off = rmean_off;
        ext_rms_inv_off  = rinv_off;
        has_obs_rms      = use_obs_rms;
    }

    void encode_rollout_mlp_fused_sample(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> obs_buf,  size_t obs_offset,
        id<MTLBuffer> rng_buf,  size_t rng_offset,
        id<MTLBuffer> act_buf,  size_t act_offset,
        id<MTLBuffer> lp_buf,   size_t lp_offset,
        id<MTLBuffer> val_buf,  size_t val_offset,
        id<MTLBuffer> mask_buf, size_t mask_offset,
        bool apply_obs_rms = false,
        bool use_action_mask = false,
        bool deterministic = false
    ) const;

    void encode_rollout_mlp_dual_sample(
        id<MTLComputeCommandEncoder> enc,
        const PufferNet& opp,
        id<MTLBuffer> obs_buf,  size_t obs_offset,
        id<MTLBuffer> rng_buf,  size_t rng_offset,
        id<MTLBuffer> act_buf,  size_t act_offset,
        id<MTLBuffer> lp_buf,   size_t lp_offset,
        id<MTLBuffer> val_buf,  size_t val_offset,
        id<MTLBuffer> mask_buf, size_t mask_offset,
        bool use_action_mask = false
    ) const;

    void encode_rollout_mlp_fused_boot(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> obs_buf,     size_t obs_offset,
        id<MTLBuffer> out_val_buf, size_t out_val_offset,
        bool apply_obs_rms = false
    ) const;

    void encode_rollout_mingru_fused_sample(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> obs_buf,  size_t obs_offset,
        id<MTLBuffer> done_buf, size_t done_offset,
        id<MTLBuffer> h_in_buf, size_t h_in_base_offset, size_t h_layer_stride_bytes,
        id<MTLBuffer> h_out_buf, size_t h_out_base_offset,
        id<MTLBuffer> rng_buf,  size_t rng_offset,
        id<MTLBuffer> act_buf,  size_t act_offset,
        id<MTLBuffer> lp_buf,   size_t lp_offset,
        id<MTLBuffer> val_buf,  size_t val_offset,
        id<MTLBuffer> mask_buf, size_t mask_offset,
        bool apply_obs_rms = false,
        bool use_action_mask = false,
        bool deterministic = false
    ) const;

    void encode_rollout_mingru_fused_boot(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> obs_buf,     size_t obs_offset,
        id<MTLBuffer> done_buf,    size_t done_offset,
        id<MTLBuffer> h_in_buf,    size_t h_in_base_offset, size_t h_layer_stride_bytes,
        id<MTLBuffer> h_out_buf,   size_t h_out_base_offset,
        id<MTLBuffer> out_val_buf, size_t out_val_offset,
        bool apply_obs_rms = false
    ) const;

    void encode_rollout_heads_sample(
        id<MTLComputeCommandEncoder> enc,
        const Tensor* x_final,
        id<MTLBuffer> rng_buf,  size_t rng_offset,
        id<MTLBuffer> act_buf,  size_t act_offset,
        id<MTLBuffer> lp_buf,   size_t lp_offset,
        id<MTLBuffer> val_buf,  size_t val_offset,
        id<MTLBuffer> mask_buf, size_t mask_offset,
        bool use_action_mask = false,
        bool deterministic = false
    ) const;

    void encode_rollout_critic_boot(
        id<MTLComputeCommandEncoder> enc,
        const Tensor* x_final,
        id<MTLBuffer> out_val_buf, size_t out_val_offset
    ) const;

    void encode_rollout_critic_ctde(
        id<MTLCommandBuffer> cmd,
        MPSMatrix* c_obs_mat,
        id<MTLBuffer> out_val_buf, size_t out_val_offset
    ) const;

    void encode_train_forward(id<MTLCommandBuffer> cmd, const Tensor& mb_dones) const;
    void encode_train_backward(id<MTLCommandBuffer> cmd, const Tensor& mb_dones) const;
    void encode_train_forward_in_enc(__strong id<MTLComputeCommandEncoder>& enc, id<MTLCommandBuffer> cmd,
                                     const Tensor& mb_dones, bool skip_heads = false) const;
    void encode_train_backward_in_enc(__strong id<MTLComputeCommandEncoder>& enc, id<MTLCommandBuffer> cmd,
                                      const Tensor& mb_dones, bool skip_heads = false) const;

    static bool peek_checkpoint(const std::string& path, CheckpointHeader& hdr);
    bool save_checkpoint(const std::string& path) const;
    bool load_checkpoint(const std::string& path);

    bool export_infer(const std::string& path) const;
    bool export_infer_json(const std::string& path) const;
    bool export_infer_mpw(const std::string& path) const;

    inline id<MTLBuffer> active_weights_buf() const {
        return use_fp16 ? weights_f16_arena.buf : weights_arena.buf;
    }
    inline size_t active_weight_offset(const Tensor& w) const {
        return use_fp16 ? (w.offset_bytes >> 1u) : w.offset_bytes;
    }

    size_t logical_param_count() const {
        size_t dummy = mp_is_continuous(act_spec.action_type) ? 0u : 1u;
        return weights_arena.logical_elems - dummy;
    }
    uint32_t padded_param_count() const { return static_cast<uint32_t>(weights_arena.padded_f32_count()); }
    double total_arena_mb() const {
        return weights_arena.mb() + (use_fp16 ? weights_f16_arena.mb() : 0.0) +
               grads_arena.mb() + opt_m_arena.mb() + opt_v_arena.mb() +
               act_arena.mb() + obs_rms_arena.mb();
    }
};

// ============================================================================
// Dashboard & Live Env 0 Snapshot (implemented in src/dashboard.mm)
// ============================================================================
struct Env0Snapshot {
    EnvType              env = EnvType::Squared;
    std::string          plugin_name;
    SquaredState         sq{};
    SnakeState           sn{};
    BreakoutState        br{};
    bool                 has_rgba = false;
    uint32_t             rgba_w   = 0;
    uint32_t             rgba_h   = 0;
    std::vector<uint8_t> rgba;
};

struct Dashboard {
    bool              use_ansi  = false;
    bool              quiet     = false;
    uint32_t          web_port  = 0;
    std::atomic<bool> stop_flag{false};
    int               server_fd = -1;
    void*             impl      = nullptr;

    void start(const EngineConfig& cfg);
    void update(const RuntimeMetrics& m, const Env0Snapshot& env0, bool force_render = false);
    void stop();
    ~Dashboard();
};

// ============================================================================
// Entry Points (implemented in ppo.mm, protein.mm, tests.mm)
// ============================================================================
struct TrainResult {
    RuntimeMetrics final_metrics;
    float          peak_ep_return = -1e9f;
    bool           success = false;
};

struct EvalResult {
    uint64_t episodes    = 0;
    uint64_t total_steps = 0;
    double   elapsed_sec = 0.0;
    double   eval_sps    = 0.0;
    double   mean_return = 0.0;
    double   std_return  = 0.0;
    double   min_return  = 0.0;
    double   max_return  = 0.0;
    double   mean_length = 0.0;
    uint32_t num_custom_metrics = 0;
    std::string custom_metric_names[MAX_CUSTOM_METRICS];
    double   custom_metric_means[MAX_CUSTOM_METRICS] = {};
    bool     success     = false;
};

TrainResult run_ppo_training(const MetalCtx& ctx, const EngineConfig& cfg);
bool        run_bc_training(const MetalCtx& ctx, const EngineConfig& cfg);
EvalResult  run_ppo_eval(const MetalCtx& ctx, const EngineConfig& cfg);
int         run_protein_sweep(const MetalCtx& ctx, const EngineConfig& base_cfg, uint32_t num_trials);
int         run_grad_tests(const MetalCtx& ctx);
int         run_env_tests(const MetalCtx& ctx);
int         run_algo_tests(const MetalCtx& ctx);
int         run_brick_tests(const MetalCtx& ctx);
int         run_profile_bench(const MetalCtx& ctx);

} // namespace mp
