#pragma once
// The v2 learning options (bench/v2/PLAN.md): which are set, and which paths of the engine implement them.
#include "metal_ctx.hpp"

#include <string>

namespace mp {

// True when any v2 learning option differs from its default.
inline bool v2_flags_set(const EngineConfig& c) {
    return c.clamp_rewards || c.vf_clip_coef > 0.0f || c.init_mode != InitMode::Orthogonal;
}

// True when an option changes the PPO loss or its update, which FlashPPO and the CPU share compute themselves. The
// reward clamp (in the advantage kernel) and the init (on the host) are outside them.
inline bool v2_loss_flags_set(const EngineConfig& c) {
    return c.vf_clip_coef > 0.0f;
}

// False, with the reason, when a v2 option is set on a mode that does not implement it.
inline bool v2_flags_supported(const EngineConfig& c, std::string* why) {
    if (!v2_flags_set(c)) return true;
    const char* mode = (c.algo == "td3")          ? "FastTD3 (--algo td3)"
                     : !c.bc_demo_path.empty()    ? "behaviour cloning (--bc)"
                     : c.eval_mode                ? "evaluation (--eval)"
                                                  : nullptr;
    if (mode == nullptr) return true;
    if (why != nullptr) {
        *why = std::string("--clamp-rewards, --vf-clip-coef and --init apply to PPO training only, not to ") + mode + ".";
    }
    return false;
}

// The fused FlashPPO kernel has its own loss; it stands aside when a v2 option changes the loss.
inline bool flash_ppo_allowed(const EngineConfig& c) {
    return !v2_loss_flags_set(c);
}

}  // namespace mp
