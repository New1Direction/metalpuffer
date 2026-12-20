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
};

// The 8-lane loss covers single-branch discrete actions with at most 8 choices (the kernel's own rule when generic).
inline bool flash_lane_loss(const ActionSpec& as) {
    return !mp_is_continuous(as.action_type) && as.action_branches == 1u && as.actor_out_dim <= 8u;
}

inline uint32_t flash_spec_flags(const FlashSpec& s) {
    return (s.contiguous      ? FLASH_SPEC_CONTIGUOUS  : 0u) | (s.use_obs_rms ? FLASH_SPEC_OBS_RMS : 0u) |
           (s.use_symlog      ? FLASH_SPEC_SYMLOG      : 0u) |
           (s.use_action_mask ? FLASH_SPEC_ACTION_MASK : 0u) | (s.lane_loss ? FLASH_SPEC_LANE_LOSS : 0u);
}

// nil when the specialization is unavailable: the caller keeps the generic pipeline.
inline id<MTLComputePipelineState> flash_ppo_h64_specialized(const MetalCtx& ctx, const FlashSpec& s) {
    if (s.obs_dim_pad == 0u || s.obs_dim_pad > 64u || s.actor_out_dim == 0u || s.minibatch == 0u) return nil;
    uint32_t ld = (s.loop_depth >= 1u && s.loop_depth <= MAX_LOOP_DEPTH) ? s.loop_depth : 1u;
    return ctx.pso_with_uint_constants("flash_ppo_train_h64_f16", {
        {FLASH_FC_K_OBS, s.obs_dim_pad}, {FLASH_FC_O, s.actor_out_dim}, {FLASH_FC_MB, s.minibatch},
        {FLASH_FC_FLAGS, flash_spec_flags(s)}, {FLASH_FC_LOOP_DEPTH, ld}});
}

}  // namespace mp
