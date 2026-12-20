#pragma once
// Specialized pipeline for flash_ppo_train_h64_f16: a run's fixed shape as function constants (see the kernel in
// shaders/ppo.metal), so the compiler unrolls the obs and action loops, turns the minibatch divide into a multiply
// and drops the branches the run never takes.
#include "metal_ctx.hpp"

namespace mp {

struct FlashSpec {
    uint32_t obs_dim_pad     = 0;
    uint32_t actor_out_dim   = 0;
    uint32_t minibatch       = 0;      // FlashPpoParams::MB: rollout columns in one minibatch
    uint32_t loop_depth      = 1;      // FlashPpoParams::loop_depth (1..MAX_LOOP_DEPTH)
    bool     contiguous      = false;  // FlashPpoParams::contiguous
    bool     use_obs_rms     = false;
    bool     use_symlog      = false;
    bool     use_action_mask = false;
    bool     lane_loss       = false;  // flash_lane_loss(): the loss runs on all 8 lanes of a sample
    bool     adv_contiguous  = false;  // FlashPpoParams::adv_contiguous (--gae-recompute)
    bool     use_w_trans     = false;  // pre-transposed W_enc^T & W_blk^T available
    bool     pin_wblk_k128   = true;   // 1-TG/core SRAM-pinned W_blk default for K_obs > 64 (measured +5..11% faster on M4!)
};

// The 8-lane loss covers single-branch discrete actions with at most 8 choices (the kernel's own rule when generic).
inline bool flash_lane_loss(const ActionSpec& as) {
    return !mp_is_continuous(as.action_type) && as.action_branches == 1u && as.actor_out_dim <= 8u;
}

inline uint32_t flash_spec_flags(const FlashSpec& s) {
    return (s.contiguous      ? FLASH_SPEC_CONTIGUOUS  : 0u) | (s.use_obs_rms    ? FLASH_SPEC_OBS_RMS     : 0u) |
           (s.use_symlog      ? FLASH_SPEC_SYMLOG      : 0u) |
           (s.use_action_mask ? FLASH_SPEC_ACTION_MASK : 0u) | (s.lane_loss      ? FLASH_SPEC_LANE_LOSS   : 0u) |
           (s.adv_contiguous  ? FLASH_SPEC_ADV_CONTIG  : 0u);
}

// nil when the specialization is unavailable: the caller keeps the generic pipeline.
inline id<MTLComputePipelineState> flash_ppo_h64_specialized(const MetalCtx& ctx, const FlashSpec& s,
                                                          const char** selected_kernel = nullptr) {
    if (s.obs_dim_pad == 0u || s.obs_dim_pad > 128u || s.actor_out_dim == 0u || s.minibatch == 0u) return nil;
    const uint32_t ld = (s.loop_depth >= 1u && s.loop_depth <= MAX_LOOP_DEPTH) ? s.loop_depth : 1u;
    const std::initializer_list<std::pair<uint32_t, uint32_t>> fcs = {
        {FLASH_FC_K_OBS, s.obs_dim_pad}, {FLASH_FC_O, s.actor_out_dim}, {FLASH_FC_MB, s.minibatch},
        {FLASH_FC_FLAGS, flash_spec_flags(s)}, {FLASH_FC_LOOP_DEPTH, ld}};
    // Metal does not guarantee a useful label on a pipeline built directly from a function.
    auto pipeline = [&](const char* name, uint32_t min_threads = 0u) -> id<MTLComputePipelineState> {
        id<MTLComputePipelineState> pso = ctx.pso_with_uint_constants(name, fcs);
        if (!pso || pso.maxTotalThreadsPerThreadgroup < min_threads) return nil;
        if (selected_kernel) *selected_kernel = name;
        return pso;
    };
    if (s.obs_dim_pad > 64u) {
        if (s.lane_loss && s.actor_out_dim < 8u) {
            const char* kname = s.pin_wblk_k128 ? "flash_ppo_train_h64_k128_1tg_f16"
                                                : "flash_ppo_train_h64_k128_2tg_f16";
            if (auto pso = pipeline(kname, 256u)) return pso;
        }
        if (auto pso = pipeline("flash_ppo_train_h64_k128_gen_f16", 256u)) return pso;
        return pipeline("flash_ppo_train_h64_f16");
    }
    const bool compact = s.lane_loss && (s.actor_out_dim < 8u) && (s.obs_dim_pad <= 40u);
    if (compact) {
        if (ld == 1u && s.use_w_trans) {
            if (auto pso = pipeline("flash_ppo_train_h64_2tg_f16", 256u)) return pso;
        }
        if (auto pso = pipeline("flash_ppo_train_h64_fast_f16", 256u)) return pso;
    }
    return pipeline("flash_ppo_train_h64_f16");
}

inline id<MTLComputePipelineState> flash_val_fwd_h64_specialized(const MetalCtx& ctx, const FlashSpec& s) {
    if (s.obs_dim_pad == 0u || s.obs_dim_pad > 128u || s.minibatch == 0u) return nil;
    const uint32_t ld = (s.loop_depth >= 1u && s.loop_depth <= MAX_LOOP_DEPTH) ? s.loop_depth : 1u;
    return ctx.pso_with_uint_constants("flash_ppo_val_fwd_h64_f16", {
        {FLASH_FC_K_OBS, s.obs_dim_pad}, {FLASH_FC_O, s.actor_out_dim}, {FLASH_FC_MB, s.minibatch},
        {FLASH_FC_FLAGS, flash_spec_flags(s)}, {FLASH_FC_LOOP_DEPTH, ld}});
}

struct RolloutSpec {
    uint32_t obs_dim_pad     = 0;
    uint32_t num_layers      = 0;
    uint32_t actor_out_dim   = 0;
    uint32_t loop_depth      = 1;
    bool     use_obs_rms     = false;
    bool     boot_only       = false;
    bool     use_action_mask = false;
    bool     use_symlog      = false;
    bool     skip_value      = false;
    bool     disc_1br_8      = false;
    bool     use_w_trans     = false;
    bool     pin_wblk        = false;
};

inline uint32_t rollout_spec_flags(const RolloutSpec& s) {
    return (s.use_obs_rms     ? ROLL_SPEC_OBS_RMS     : 0u) |
           (s.boot_only       ? ROLL_SPEC_BOOT_ONLY   : 0u) |
           (s.use_action_mask ? ROLL_SPEC_ACTION_MASK : 0u) |
           (s.use_symlog      ? ROLL_SPEC_SYMLOG      : 0u) |
           (s.skip_value      ? ROLL_SPEC_SKIP_VAL    : 0u) |
           (s.disc_1br_8      ? ROLL_SPEC_DISC_1BR_8  : 0u) |
           (s.use_w_trans     ? ROLL_SPEC_W_TRANS     : 0u);
}

inline id<MTLComputePipelineState> rollout_mlp_h64_specialized(const MetalCtx& ctx, const RolloutSpec& s) {
    if (s.obs_dim_pad == 0u || s.actor_out_dim == 0u) return nil;
    const uint32_t ld = (s.loop_depth >= 1u && s.loop_depth <= MAX_LOOP_DEPTH) ? s.loop_depth : 1u;
    const char* kname = "sgm_mlp_fused_rollout_h64_f16";
    if (s.use_w_trans && s.num_layers == 1u) {
        kname = (s.pin_wblk && ld >= 2u) ? "sgm_mlp_fused_rollout_h64_pin_f16"
                                         : "sgm_mlp_fused_rollout_h64_wt_f16";
    }
    return ctx.pso_with_uint_constants(kname, {
        {ROLL_FC_K_OBS, s.obs_dim_pad}, {ROLL_FC_L, s.num_layers}, {ROLL_FC_O, s.actor_out_dim},
        {ROLL_FC_FLAGS, rollout_spec_flags(s)}, {ROLL_FC_LOOP_DEPTH, ld}});
}

inline id<MTLComputePipelineState> rollout_mlp_dual_h64_specialized(const MetalCtx& ctx, const RolloutSpec& s) {
    if (s.obs_dim_pad == 0u || s.actor_out_dim == 0u) return nil;
    const uint32_t ld = (s.loop_depth >= 1u && s.loop_depth <= MAX_LOOP_DEPTH) ? s.loop_depth : 1u;
    RolloutSpec ds = s;
    ds.use_w_trans = false;
    ds.pin_wblk    = false;
    return ctx.pso_with_uint_constants("sgm_mlp_dual_rollout_h64_f16", {
        {ROLL_FC_K_OBS, ds.obs_dim_pad}, {ROLL_FC_L, ds.num_layers}, {ROLL_FC_O, ds.actor_out_dim},
        {ROLL_FC_FLAGS, rollout_spec_flags(ds)}, {ROLL_FC_LOOP_DEPTH, ld}});
}

}  // namespace mp
