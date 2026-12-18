#pragma once
// The v2 learning options (bench/v2/PLAN.md): which are set, and which paths of the engine implement them.
#include "metal_ctx.hpp"

#include <string>

namespace mp {

// True when any v2 learning option differs from its default.
inline bool v2_flags_set(const EngineConfig& c) {
    return c.clamp_rewards || c.vf_clip_coef > 0.0f || c.init_mode != InitMode::Orthogonal || c.gae_recompute;
}

// True when an option changes the PPO loss or its update, which FlashPPO and the CPU share compute themselves. The
// reward clamp (in the advantage kernel) and the init (on the host) are outside them.
inline bool v2_loss_flags_set(const EngineConfig& c) {
    return c.vf_clip_coef > 0.0f || c.gae_recompute;
}

// False, with the reason, when a v2 option is set on a mode that does not implement it.
inline bool v2_flags_supported(const EngineConfig& c, std::string* why) {
    if (!v2_flags_set(c)) return true;
    const char* mode = (c.algo == "td3")          ? "FastTD3 (--algo td3)"
                     : !c.bc_demo_path.empty()    ? "behaviour cloning (--bc)"
                     : c.eval_mode                ? "evaluation (--eval)"
                                                  : nullptr;
    const auto refuse = [why](const std::string& text) {
        if (why != nullptr) *why = text;
        return false;
    };
    if (mode != nullptr) {
        return refuse(std::string("--clamp-rewards, --vf-clip-coef, --init and --gae-recompute apply to PPO training "
                                  "only, not to ") + mode + ".");
    }
    if (c.gae_recompute && (c.use_symlog || c.self_play || c.num_policies > 1u || !c.kl_ref_path.empty())) {
        return refuse("--gae-recompute is not written for --symlog, --self-play, --num-policies or --kl-ref.");
    }
    return true;
}

// The fused FlashPPO kernel has its own loss; it stands aside when a v2 option changes the loss.
inline bool flash_ppo_allowed(const EngineConfig& c) {
    return !v2_loss_flags_set(c);
}

}  // namespace mp
