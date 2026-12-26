#ifndef METALPUFFER_COMMON_H
#define METALPUFFER_COMMON_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;

// Metal fast tanh can overflow internally for a finite preactivation (44.375
// on M4). Beyond 16 the true value already rounds to +/-1 in binary32.
// Keep NaN inputs visible to the trainer's nonfinite check.
template <typename T>
static inline T mp_gru_tanh_input(T x) {
    return select(x, copysign(T(16.0f), x), abs(x) > T(16.0f));
}

template <typename T>
static inline T mp_gru_tanh(T x) {
    return tanh(mp_gru_tanh_input(x));
}

#define MP_THREAD thread
#define MP_DEVICE device
#define MP_CONST  constant
#define MP_INLINE inline
#else
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <math.h>
#define MP_THREAD
#define MP_DEVICE
#define MP_CONST  const
#define MP_INLINE static inline
#endif

// ============================================================================
// Environment, Action Space & Telemetry Constants
// ============================================================================
#define ENV_SQUARED     0u
#define ENV_SNAKE       1u
#define ENV_BREAKOUT    2u
#define ENV_PLUGIN_CPU  3u
#define ENV_PLUGIN_GPU  4u

#define ACT_DISCRETE        0u
#define ACT_MULTIDISCRETE   1u
#define ACT_CONTINUOUS      2u
#define ACT_CONTINUOUS_TANH 3u
#define MAX_ACT_BRANCHES    8u
#define MAX_ACT_HEAD_DIM    32u
#define MAX_CONT_DIM        16u
#define MAX_CUSTOM_METRICS  4u
#define MAX_POLICIES        4u
#define MP_RENDER_SIZE      64u

#define ARCH_MINGRU         0u
#define ARCH_MLP            1u
#define MAX_LOOP_DEPTH      4u

#define MAX_ENTITIES        32u
#define MAX_ENT_HEAD_DIM    32u

// 32-bin Fisher-normalized HL-Gauss distributional critic on symmetric linear support [-16.0, +16.0] (Farebrother et al., ICML 2024).
// E[V] = sum_k p_k * c_k preserves exact Bellman linearity on bimodal return distributions with zero Jensen bias,
// and scaling CE(q || p) by HL_SIGMA_SQ gives exact unit Fisher curvature d^2 L / dV^2 = 1 across the entire support.
#define HL_GAUSS_BINS       32u
#define HL_V_MIN            (-16.0f)
#define HL_V_MAX            (16.0f)
#define HL_DELTA            ((HL_V_MAX - HL_V_MIN) / (float)HL_GAUSS_BINS)
#define HL_SIGMA            (0.75f * HL_DELTA)
#define HL_SIGMA_SQ         (HL_SIGMA * HL_SIGMA)
#define HL_INV_SQRT2_SIGMA  (0.94280904f)

// Numerical Recipes Chebyshev erfc approximation: max abs error < 1.2e-7 across (-inf, +inf) on both Metal GPU & CPU.
MP_INLINE float mp_erf_f32(float x) {
    const float z = fabs(x);
    const float t = 1.0f / (1.0f + 0.5f * z);
    const float poly = t * exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f +
                       t * (0.09678418f + t * (-0.18628806f + t * (0.27886807f +
                       t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f +
                       t * 0.17087277f)))))))));
    const float res = 1.0f - poly;
    return (x >= 0.0f) ? res : -res;
}

MP_INLINE bool mp_is_continuous(uint32_t t) {
    return (t == ACT_CONTINUOUS) || (t == ACT_CONTINUOUS_TANH);
}

#define SQUARED_GRID      11
#define SQUARED_OBS_DIM   16u
#define SQUARED_ACTIONS   4u
#define SQUARED_MAX_STEP  64u

#define SNAKE_GRID        12
#define SNAKE_CELLS       144
#define SNAKE_OBS_DIM     448u
#define SNAKE_ACTIONS     4u
#define SNAKE_STARVE      120u

#define BREAKOUT_ROWS     4
#define BREAKOUT_COLS     8
#define BREAKOUT_BRICKS   32
#define BREAKOUT_OBS_DIM  37u
#define BREAKOUT_ACTIONS  3u
#define BREAKOUT_MAX_STEP 1000u

#define STATS_RING_SIZE   16384u
#define STATS_RING_MASK   (STATS_RING_SIZE - 1u)

// flash_ppo_train_h64_f16 specialization (shaders/ppo.metal, src/flash_spec.hpp): function-constant indices
// and the bits of FLASH_FC_FLAGS.
#define FLASH_FC_K_OBS          10
#define FLASH_FC_O              11
#define FLASH_FC_MB             12
#define FLASH_FC_FLAGS          13
#define FLASH_FC_LOOP_DEPTH     14
#define FLASH_SPEC_CONTIGUOUS   1u
#define FLASH_SPEC_OBS_RMS      2u
#define FLASH_SPEC_SYMLOG       4u
#define FLASH_SPEC_ACTION_MASK  8u
#define FLASH_SPEC_LANE_LOSS    16u
#define FLASH_SPEC_ADV_CONTIG   32u

// sgm_mlp_fused_rollout_h64_f16 specialization (shaders/puffernet.metal, src/flash_spec.hpp).
#define ROLL_FC_K_OBS           20
#define ROLL_FC_L               21
#define ROLL_FC_O               22
#define ROLL_FC_FLAGS           23
#define ROLL_FC_LOOP_DEPTH      24
#define ROLL_SPEC_OBS_RMS       1u
#define ROLL_SPEC_BOOT_ONLY     2u
#define ROLL_SPEC_ACTION_MASK   4u
#define ROLL_SPEC_SYMLOG        8u
#define ROLL_SPEC_SKIP_VAL      16u
#define ROLL_SPEC_DISC_1BR_8    32u
#define ROLL_SPEC_W_TRANS       64u

// ============================================================================
// PCG32 Inline RNG (Bit-Exact Across C11 CPU & Metal GPU)
// ============================================================================
typedef struct {
    uint64_t state;
    uint64_t inc;
} Pcg32;

MP_INLINE uint32_t pcg32_next(MP_THREAD Pcg32* rng) {
    uint64_t oldstate = rng->state;
    rng->state = oldstate * 6364136223846793005ULL + (rng->inc | 1ULL);
    uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = (uint32_t)(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((32u - rot) & 31u));
}

MP_INLINE void pcg32_seed(MP_THREAD Pcg32* rng, uint64_t initstate, uint64_t initseq) {
    rng->state = 0ULL;
    rng->inc = (initseq << 1u) | 1ULL;
    (void)pcg32_next(rng);
    rng->state += initstate;
    (void)pcg32_next(rng);
}

MP_INLINE float pcg32_uniform(MP_THREAD Pcg32* rng) {
    return (float)(pcg32_next(rng) >> 8u) * (1.0f / 16777216.0f);
}

MP_INLINE uint32_t pcg32_bounded(MP_THREAD Pcg32* rng, uint32_t bound) {
    uint32_t threshold = (0u - bound) % bound;
    for (;;) {
        uint32_t r = pcg32_next(rng);
        if (r >= threshold) {
            return r % bound;
        }
    }
}

// ============================================================================
// Built-in Environment State Structs (Identical Layout on CPU & GPU)
// ============================================================================
typedef struct {
    Pcg32    rng;
    int32_t  ax;
    int32_t  ay;
    int32_t  tx;
    int32_t  ty;
    uint32_t step;
    float    ep_return;
} SquaredState;

typedef struct {
    Pcg32    rng;
    uint8_t  body_x[SNAKE_CELLS];
    uint8_t  body_y[SNAKE_CELLS];
    uint8_t  grid[SNAKE_CELLS];
    uint16_t head_idx;
    uint16_t length;
    uint16_t steps_since_food;
    uint16_t ep_len;
    uint8_t  dir;
    uint8_t  food_x;
    uint8_t  food_y;
    uint8_t  pad0;
    float    ep_return;
} SnakeState;

typedef struct {
    Pcg32    rng;
    float    paddle_x;
    float    ball_x;
    float    ball_y;
    float    ball_vx;
    float    ball_vy;
    uint8_t  bricks[BREAKOUT_BRICKS];
    uint16_t bricks_left;
    uint16_t step;
    uint16_t steps_since_hit;
    uint16_t pad0;
    float    ep_return;
} BreakoutState;

// ============================================================================
// Episode Stats Ring Buffer (Shared UMA, up to 4 custom plugin metrics)
// ============================================================================
typedef struct {
#ifdef __METAL_VERSION__
    atomic_uint write_idx;
#else
    uint32_t write_idx;
#endif
    uint32_t num_metrics;
    uint32_t pad[2];
    float    returns[STATS_RING_SIZE];
    float    lengths[STATS_RING_SIZE];
    float    metrics[MAX_CUSTOM_METRICS][STATS_RING_SIZE];
} EpisodeStatsBuf;

// ============================================================================
// Kernel Uniform Parameter Structs
// ============================================================================
typedef struct {
    uint32_t N;
    uint32_t D;
    uint32_t D_stride;
    float    scale;
} BiasActParams;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t write_pre;
} SgmGemmParams;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t add_bias;
} SgmLinearParams;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t dy_stride;
    uint32_t mode; // 0=overwrite, 1=accum(+=), 2=fused SiLU bwd, 3=accum + fused SiLU bwd
    uint32_t pad0;
} SgmDxParams;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t dy_stride;
    uint32_t split_k;
    uint32_t write_db;
    float    scale;
    uint32_t accum_dw; // 0 = overwrite dW, 1 = accumulate (+=) into dW
} SgmDwParams;

typedef struct {
    uint32_t N;
    uint32_t H;
    uint32_t O;
    uint32_t dy_stride;
    uint32_t has_critic;
    uint32_t do_silu;
} TrainHeadsParams;

typedef struct {
    uint32_t B;
    uint32_t obs_dim;
    uint32_t obs_dim_pad;
    uint32_t num_layers;
    uint32_t use_obs_rms;
    uint32_t boot_only;      // 0 = full actor+critic+sample, 1 = critic bootstrap only
    uint32_t w_enc_off;      // element offset (offset_bytes >> 2)
    uint32_t b_enc_off;
    uint32_t w_blk_off[8];
    uint32_t b_blk_off[8];
    uint32_t b_loop_off[8];  // element offset of untied loop biases [R-1, H] when loop_depth > 1
    uint32_t g_loop_off[8];  // element offset of untied loop residual gates [R, H] when loop_depth > 1
    uint32_t w_act_off;
    uint32_t b_act_off;
    uint32_t w_crt_off;
    uint32_t b_crt_off;
    uint32_t log_std_off;
    uint32_t loop_depth;     // 1 = standard MLP, 2..4 = SRAM looped-depth residual MLP
    uint32_t w_enc_t_off;    // half offset in weights_f16_arena for W_enc^T [K8, 64] (0 = disabled)
    uint32_t w_blk_t_off;    // half offset in weights_f16_arena for W_blk^T [64, 64] (0 = disabled)
} FusedRolloutParams;

// mingru_fused_rollout_h32_f16 / mingru_fused_rollout_sample_h32_f16 (shaders/fused.metal). Offsets count elements of
// the arena they index.
typedef struct {
    uint32_t B;
    uint32_t K;                // the observation row's length in halves (the encoder's padded input size)
    uint32_t num_layers;
    uint32_t h_layer_stride;   // halves from one layer's recurrent state to the next
    uint32_t w_enc_off;
    uint32_t b_enc_off;
    uint32_t w_blk_off[8];
    uint32_t b_blk_off[8];
    uint32_t obs_dim;          // logical obs_dim (for inline obs_rms)
    uint32_t use_obs_rms;      // 1 = normalize & clamp(-10, 10)
    uint32_t boot_only;        // 1 = critic bootstrap only (mingru_fused_rollout_sample_h32_f16)
    uint32_t w_act_off;
    uint32_t b_act_off;
    uint32_t w_crt_off;
    uint32_t b_crt_off;
    uint32_t log_std_off;
    uint32_t rms_norm;
} FusedMinGRUParams;

// mingru_fused_train_fwd_h32_f16 (shaders/fused.metal). Rows are time-major: row = t * MB + b. The *_off fields
// count halves from the start of the activation arena, except the weights' (elements of their own arenas).
typedef struct {
    uint32_t MB;               // sequences in the minibatch
    uint32_t T;                // steps per sequence: 8, 16, 32 or 64
    uint32_t K;                // the observation row's length in halves
    uint32_t num_layers;
    uint32_t w_enc_off;
    uint32_t b_enc_off;
    uint32_t w_blk_off[8];
    uint32_t b_blk_off[8];
    uint32_t obs_off;
    uint32_t enc_u_off;
    uint32_t x_off[9];         // each layer's input; x_off[num_layers] is what the heads read
    uint32_t proj_off[8];
    uint32_t mg_off[8];
    uint32_t h0_off[8];
    uint32_t gather;           // --fused-gather: 1 = each row's observation comes from the rollout's storage
    uint32_t src_envs;         //   its environments per step: the row of step t, environment e is t * src_envs + e
    uint32_t store_gates;      // --fused-scan: 1 = proj_off receives post-activation (z, h_tilde, g) in half
    uint32_t do_critic;        // --fused-heads: 1 = compute t_values [T, MB] inline at the end of layer L-1
    uint32_t tile_top_x;       // --fused-heads + --fused-scan: 1 = write x_off[num_layers] in tile-contiguous [tiles, 64, 32]
    uint32_t w_crt_off;        // element offset (W_critic.offset_bytes >> 2)
    uint32_t b_crt_off;        // element offset (b_critic.offset_bytes >> 2)
    uint32_t hl_gauss;         // 1 = 32-bin Fisher-normalized HL-Gauss distributional critic on [-16, +16]
    uint32_t do_gae;           // 1 = fuse inline SRAM GAE (--gae-recompute) at the end of critic forward
    uint32_t gae_contiguous;   // 1 = src_b is mb, 0 = src_b is perm[mb]
    uint32_t clamp_rewards;    // 1 = clamp(reward, -1, 1)
    float    gamma;
    float    gae_lambda;
    uint32_t rms_norm;
    uint32_t skip_obs_write;   // 1 = bwd_enc reads obs_src via perm directly, so skip writing gathered t_obs
    uint32_t perm_dones_h0;    // 1 = dones & h0_src are ungathered rollout buffers indexed via perm[b]
    uint32_t h0_src_stride;    // src_envs * 32 halves per layer when perm_dones_h0 == 1
    uint32_t fuse_heads_loss;  // 1 = evaluate Actor heads + PPO loss + head dW/db + d_cur inline out of SRAM
    uint32_t d_cur_off;        // half offset in act arena for tile-contiguous d_cur [tiles, 64, 32]
    uint32_t w_act_off;        // half element offset (offset_bytes >> 2) in weights_f16_arena
    uint32_t b_act_off;        // float element offset (offset_bytes >> 2) in weights_arena
    uint32_t heads_groups;     // total tile groups written to dw_part for mingru_heads_ppo_finalize
} FusedTrainFwdParams;

// mingru_heads_ppo_loss_bwd_h32_f16 + mingru_heads_ppo_finalize (shaders/fused.metal): fuses Actor head forward,
// PPO policy + value loss, metrics reduction, and Actor/Critic head backward (dX + dW + db) in one pass over x_top.
typedef struct {
    uint32_t MB;
    uint32_t T;
    uint32_t groups;
    uint32_t tiles_per_group;
    uint32_t tile_x;           // 1 = x_top is tile-contiguous [tiles, 64, 32], 0 = time-major [T, MB, 32]
    uint32_t tile_dy;          // 1 = write d_cur in tile-contiguous [tiles, 64, 32], 0 = time-major [T, MB, 32]
    uint32_t do_silu;          // 1 = apply SiLU'(enc_u + b_enc) when num_layers == 0
    uint32_t write_logits;     // 1 = also write t_logits [N, O] (used by unit checks)
    uint32_t x_top_off;        // half offset in act arena
    uint32_t d_cur_off;        // half offset in act arena
    uint32_t enc_u_off;        // half offset in act arena
    uint32_t w_act_off;        // element offset in weights_f16
    uint32_t b_act_off;        // element offset in weights_f32
    uint32_t w_crt_off;        // element offset in weights_f16
    uint32_t b_crt_off;        // element offset in weights_f32
    uint32_t b_enc_off;        // element offset in weights_f32
    uint32_t dw_act_off;       // float offset in grads_arena
    uint32_t db_act_off;       // float offset in grads_arena
    uint32_t dw_crt_off;       // float offset in grads_arena
    uint32_t db_crt_off;       // float offset in grads_arena
    float    db_scale;
    uint32_t hl_gauss;
    uint32_t perm_scalars;     // 1 = actions, old_logprobs, old_values (and adv/ret if !adv_is_mb) indexed via perm
    uint32_t adv_is_mb;        // 1 = advantages & returns are already [T, MB] even when perm_scalars == 1
    uint32_t src_envs;
    uint32_t contiguous;
} FusedHeadsPpoParams;

typedef struct {
    uint32_t padded_params;
    float    inv_n;
} CpuGradAddParams;

#define LIVE_ENV_NONE            0u
#define LIVE_ENV_PUFFER_BREAKOUT 1u
#define LIVE_ENV_DUEL_ARENA      2u
#define LIVE_ENV_BREAKOUT        3u
#define LIVE_ENV_SQUARED         4u
#define LIVE_ENV_SNAKE           5u

typedef struct {
    uint32_t env_kind;       // LIVE_ENV_*
    uint32_t num_instances;  // state structs in buffer (num_envs, or num_envs/2 for 2-agent duel_arena)
    uint32_t grid_cols;      // e.g. 64, 32, 8, 1
    uint32_t grid_rows;      // e.g. 64, 32, 8, 1
    uint32_t base_env;       // starting instance index for sub-grids / hero zoom
    uint32_t tex_w;
    uint32_t tex_h;
    uint32_t frame_idx;
} LiveRenderParams;

// mingru_fused_train_bwd_h32_f16 (shaders/fused.metal): one MinGRU + highway layer's backward pass. Offsets as in
// FusedTrainFwdParams.
typedef struct {
    uint32_t MB;               // sequences in the minibatch
    uint32_t T;                // steps per sequence: 8, 16, 32 or 64
    uint32_t tiles_per_group;  // 64-row tiles each threadgroup walks; its sums over them are one partial
    uint32_t to_encoder;       // 1 for layer 0: the output is the gradient of the encoder's pre-activation
    uint32_t keep_d_proj;      // 1: also write the gate gradients to d_proj_off (the checks read them)
    uint32_t w_blk_off;
    uint32_t b_blk_off;
    uint32_t b_enc_off;
    uint32_t dy_off;           // gradient of the layer's output [N, 32]
    uint32_t x_off;            // the layer's input
    uint32_t mg_off;           // its recurrent states
    uint32_t proj_off;         // its projection [N, 96]
    uint32_t h0_off;           // its initial state [MB, 32]
    uint32_t enc_u_off;        // the encoder's pre-activation, read when to_encoder is 1
    uint32_t out_off;          // gradient of the layer's input (or of the encoder's pre-activation) [N, 32]
    uint32_t d_proj_off;       // [N, 96], written when keep_d_proj is 1
} FusedTrainBwdParams;

// mingru_fast_train_bwd_layer_h32_f16 (shaders/fused.metal): low-VGPR 15 KB-SRAM (2 TGs/core on M4) transcendental-free
// backward kernel operating on tile-contiguous [tiles, 64, C] internal activations.
typedef struct {
    uint32_t MB;
    uint32_t T;
    uint32_t groups;
    uint32_t tiles_per_group;
    uint32_t dy_time_major;    // 1 on top layer L-1 (reads time-major t_d_cur), 0 on lower layers (tile-contiguous)
    uint32_t to_encoder;       // 1 on layer 0 (applies encoder SiLU' and writes time-major t_d_enc_u)
    uint32_t w_blk_off;
    uint32_t b_enc_off;
    uint32_t dy_off;
    uint32_t x_off;
    uint32_t mg_off;
    uint32_t proj_off;
    uint32_t h0_off;
    uint32_t enc_u_off;
    uint32_t out_off;
    uint32_t rms_norm;
} FusedTrainBwdFastParams;

typedef struct {
    uint32_t MB;
    uint32_t T;
    uint32_t num_layers;
    uint32_t groups;
    uint32_t tiles;
    uint32_t dy_time_major;    // 1 if incoming top dy is time-major [T, MB, 32], 0 if tile-contiguous [tiles, 64, 32]
    uint32_t dy_off;
    uint32_t enc_u_off;
    uint32_t out_off;
    uint32_t b_enc_off;
    uint32_t w_blk_off[8];
    uint32_t x_off[8];
    uint32_t mg_off[8];
    uint32_t proj_off[8];
    uint32_t h0_off[8];
    uint32_t rms_norm;
    uint32_t perm_dones_h0;    // 1 = dones & h0_src are ungathered rollout buffers indexed via perm[b]
    uint32_t src_envs;
    uint32_t h0_src_stride;
    uint32_t gae_contiguous;
} FusedFlashBwdAllParams;

typedef struct {
    uint32_t num_layers;
    uint32_t groups;
    float    scale;
    uint32_t d_w_off[8];       // float offsets in grads_arena
    uint32_t d_b_off[8];       // float offsets in grads_arena
} FusedBwdReduceAllParams;

typedef struct {
    uint32_t T;
    uint32_t B_total;
    uint32_t MB;
    uint32_t mb_offset;
    uint32_t obs_dim;
    uint32_t obs_dim_pad;
    uint32_t use_obs_rms;
    uint32_t contiguous;     // 1 = sample i directly, 0 = perm[mb_offset + mb]
    uint32_t num_slices;     // persistent TG count
    uint32_t padded_params;  // padded_param_count() of weights_arena / grads_arena
    uint32_t w_enc_off;      // element offsets (offset_bytes >> 2)
    uint32_t b_enc_off;
    uint32_t w_blk_off;
    uint32_t b_blk_off;
    uint32_t b_loop_off;     // element offset of layers[0].b_loop [R-1, H] when loop_depth > 1
    uint32_t g_loop_off;     // element offset of layers[0].g_loop [R, H]   when loop_depth > 1
    uint32_t w_act_off;
    uint32_t b_act_off;
    uint32_t w_crt_off;
    uint32_t b_crt_off;
    uint32_t log_std_off;
    uint32_t cpu_slices;     // 1 = flash_ppo_reduce adds CpuPpo's row (its buffer 5)
    uint32_t w_enc_t_off;    // half offset in weights_f16_arena for W_enc^T [obs_dim_pad, 64] (0 = disabled)
    uint32_t w_blk_t_off;    // half offset in weights_f16_arena for W_blk^T [64, 64] (0 = disabled)
    uint32_t loop_depth;     // 1 = standard MLP, 2..4 = SRAM looped-depth residual MLP
    uint32_t adv_contiguous; // 1 = advantages & returns are minibatch-contiguous [0..N_mb) (--gae-recompute)
} FlashPpoParams;

typedef struct {
    uint32_t total_params;
    uint32_t w_enc_off;
    uint32_t enc_cols;
    uint32_t w_blk_off;
    uint32_t w_enc_t_off;
    uint32_t w_blk_t_off;
} FlashTransParams;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t dy_stride;
    uint32_t split_k;
    uint32_t write_db;
    float    scale;
    uint32_t MB;
    uint32_t src_envs;
    uint32_t contiguous;
} SgmDwGatherParams;

typedef struct {
    uint32_t num_mats;
    uint32_t has_f16;
    float    muon_lr;
    float    momentum;
    uint32_t adam_groups;   // threadgroups that share the parameters Muon leaves to AdamW
} MuonFusedParams;

typedef struct {
    uint32_t N;
    uint32_t out_dim;
    float    rnd_coef;
    float    clip_val;
} RndParams;

typedef struct {
    uint32_t N;
    uint32_t B;
    uint32_t obs_dim;
    uint32_t obs_dim_pad;
    uint32_t act_dim;
    uint32_t sa_pad;
    uint32_t replay_cap;
    uint32_t write_pos;
    uint32_t cur_size;
    float    gamma;
    float    tau;
    float    explore_noise;
    float    policy_noise;
    float    noise_clip;
    float    inv_batch;
    uint32_t use_obs_rms;
    uint32_t seed_step;
    float    pre_act_reg; // pre-tanh L2 action regularization (prevents bang-bang tanh saturation)
} Td3Params;

typedef struct {
    uint32_t N;
    uint32_t C_in;
    uint32_t H_in;
    uint32_t W_in;
    uint32_t C_out;
    uint32_t H_out;
    uint32_t W_out;
    uint32_t stride;
    uint32_t in_sample_stride;  // elements per sample in input buffer (obs_dim_pad for Conv1, C1*H1*W1 for Conv2)
    uint32_t write_pre;         // 1 in training (stores pre-SiLU), 0 in rollout
    float    grad_scale;        // 1/N in FP16 dW/db, 1.0 in FP32
    uint32_t split_n;           // N-chunks for tiled dW/db reduction
} ConvParams;

typedef struct {
    uint32_t N;
    uint32_t conv_dim;     // C2 * H2 * W2
    uint32_t flat_dim;     // obs_dim - C_in*H_in*W_in
    uint32_t flat_offset;  // C_in*H_in*W_in
    uint32_t obs_stride;   // obs_dim_pad
    uint32_t out_stride;   // enc_in_pad
    uint32_t pad0;
    uint32_t pad1;
} PackConvParams;

typedef struct {
    uint32_t T;
    uint32_t B;
    uint32_t H;
} MinGRUParams;

typedef struct {
    uint32_t N;
    uint32_t H;
} HighwayParams;

typedef struct {
    uint32_t B;
    uint32_t H;
    uint32_t actor_out_dim;    // sum(branch_sizes) or cont_dim
    uint32_t action_type;      // ACT_DISCRETE, ACT_MULTIDISCRETE, ACT_CONTINUOUS, ACT_CONTINUOUS_TANH
    uint32_t action_branches;  // 1 (discrete), K (multidiscrete), D (continuous)
    uint32_t deterministic;    // 0 = sample, 1 = argmax / mean (for --eval)
    uint32_t use_action_mask;  // 0 or 1
    uint32_t use_symlog;       // 0 or 1 (apply symexp to critic output)
    uint32_t step_seed_lo;
    uint32_t step_seed_hi;
    uint32_t skip_value;       // 1 = Asymmetric CTDE critic writes value separately
    uint32_t hl_gauss;         // 1 = 32-bin HL-Gauss distributional critic
    uint32_t branch_sizes[MAX_ACT_BRANCHES];
} SampleParams;

typedef struct {
    uint32_t num_envs;
    uint32_t obs_dim;
    uint32_t obs_dim_pad;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t action_stride;    // 1 (discrete), K (multidiscrete), D (continuous)
    uint32_t actor_out_dim;    // stride for action_masks [num_envs, actor_out_dim]
    float    difficulty;       // [0.0, 1.0] auto-curriculum difficulty scalar
    uint32_t critic_obs_dim;   // 0 (shared critic) or >0 (Asymmetric CTDE privileged critic obs)
    uint32_t critic_obs_pad;   // padded critic_obs stride
    uint32_t render_w;         // width for optional mp_env_render
    uint32_t render_h;         // height for optional mp_env_render
} EnvKernelParams;

typedef struct {
    uint32_t T;
    uint32_t B;
    float    gamma;
    float    gae_lambda;
} GaeParams;

typedef struct {
    uint32_t T;
    uint32_t B_total;
    uint32_t MB;
    uint32_t mb_offset;        // the minibatch's first entry in the permutation
    uint32_t contiguous;       // 1: the minibatch is env columns 0..MB-1 and the permutation is not read
    uint32_t clamp_rewards;    // 1: read each reward clamped to [-1, 1]
    float    gamma;
    float    gae_lambda;
} GaeMbParams;

typedef struct {
    uint32_t T;
    uint32_t B_total;
    uint32_t MB;
    uint32_t obs_dim;
    uint32_t obs_dim_pad;
    uint32_t H;
    uint32_t L;
    uint32_t mb_offset;
    uint32_t action_stride;
    uint32_t use_obs_rms;
    uint32_t actor_out_dim;
    uint32_t skip_adv_ret;     // 1 = --gae-recompute overwrites mb_adv/mb_ret, so skip dead copies
} GatherParams;

typedef struct {
    uint32_t N;
    uint32_t actor_out_dim;
    uint32_t actor_out_pad;
    uint32_t normalize_adv;
    uint32_t action_type;
    uint32_t action_branches;
    uint32_t use_action_mask;
    uint32_t use_symlog;
    float    clip_coef;
    float    vf_coef;
    float    ent_coef;
    float    grad_scale;
    float    kl_coef;          // >0 enables KL-anchored PPO against frozen reference policy
    float    vf_clip_coef;     // the value loss's clip range; <= 0 uses clip_coef
    uint32_t hl_gauss;         // 1 = 32-bin HL-Gauss cross-entropy critic loss
    uint32_t branch_sizes[MAX_ACT_BRANCHES];
} PpoLossParams;

typedef struct {
    uint32_t total_params;
    uint32_t num_groups;
    float    lr;
    float    beta1;
    float    beta2;
    float    eps;
    float    weight_decay;
    float    max_grad_norm;
    float    bc1_inv;
    float    bc2_inv;
} AdamWParams;

// One weight matrix that Muon orthogonalises: `rows` x `cols`, stored in the parameter arenas as rows of `stride`
// floats, in one or two row segments (the decoder is the actor's rows followed by the critic's).
typedef struct {
    uint32_t seg_off[2];    // each segment's first float in the weight, gradient and momentum arenas
    uint32_t seg_rows[2];   // rows in each segment; the second may be 0
    uint32_t rows;
    uint32_t cols;
    uint32_t stride;
    uint32_t x_off;         // scratch: two rows x cols copies of the update
    uint32_t a_off;         // scratch: the n x n Gram matrix, n = min(rows, cols)
    uint32_t m_off;         // scratch: the n x n polynomial of the Gram matrix
} MuonMat;

typedef struct {
    uint32_t has_f16;       // 1: mirror each updated weight into the fp16 arena
    float    lr;            // Muon's learning rate
    float    momentum;
    float    weight_decay;
    float    max_grad_norm;
} MuonParams;

// Weights that one threadgroup of muon_split_end updates.
#define MUON_SPLIT_PIECE 8192u

typedef struct {
    uint32_t N;
    uint32_t ego_dim;
    uint32_t ego_pad;
    uint32_t max_entities;
    uint32_t ent_dim;
    uint32_t ent_pad;
    uint32_t embed_dim;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t obs_stride;
    uint32_t enc_in_pad;
    float    inv_sqrt_dh;
} EntityParams;

// Parameters of one matrix kernel whose row count the GPU fills in (entity_live_scan).
typedef struct {
    uint32_t params[8];   // SgmGemmParams, SgmLinearParams, SgmDxParams or SgmDwParams, filled by the host
    uint32_t groups[3];   // threadgroups for an indirect dispatch, x and z filled by the host
    uint32_t row_word;    // which word of params is the row count: 2 for SgmDwParams (K), 0 for the others (M)
    uint32_t pad[4];
} LiveArgs;

typedef struct {
    uint32_t N;
    uint32_t obs_dim;
    uint32_t obs_dim_pad;
    uint32_t skip_from; // if >0, skip normalizing d >= skip_from (preserves entity permutation invariance & presence mask!)
} ObsRmsParams;

typedef struct {
    float pg_loss;
    float vf_loss;
    float ent_loss;
    float approx_kl;
    float clipfrac;
    float grad_norm;
    float adv_mean;
    float adv_inv_std;
} PpoMetricsBuf;

#ifndef __METAL_VERSION__
// Binary Behavior Cloning Demonstration File Header ("MPDM" v1)
typedef struct {
    uint32_t magic;                           // 0x4D50444Du ("MPDM")
    uint32_t version;                         // 1u
    uint32_t obs_dim;
    uint32_t action_type;
    uint32_t action_branches;
    uint32_t branch_sizes[MAX_ACT_BRANCHES];
    uint32_t actor_out_dim;
    uint32_t has_masks;                       // 0 or 1
    uint64_t num_transitions;
} MPDemoHeader;
#endif

#endif // METALPUFFER_COMMON_H
