#pragma once
// The v2 learning options (bench/v2/PLAN.md): which are set, and which paths of the engine implement them.
#include "metal_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace mp {

// True when any v2 learning option differs from its default.
inline bool v2_flags_set(const EngineConfig& c) {
    return c.clamp_rewards || c.vf_clip_coef > 0.0f || c.init_mode != InitMode::Orthogonal || c.gae_recompute ||
           c.opt != OptKind::AdamW || c.lr_schedule != LrSchedule::Linear || !c.adv_norm;
}

// True when an option changes the PPO loss or its update, which FlashPPO and the CPU share compute themselves. The
// reward clamp (in the advantage kernel), the init (on the host) and the schedule (it only sets the rate) are
// outside them.
inline bool v2_loss_flags_set(const EngineConfig& c) {
    return c.vf_clip_coef > 0.0f || c.gae_recompute || c.opt != OptKind::AdamW || !c.adv_norm;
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
        return refuse(std::string("The v2 learning options (--clamp-rewards, --vf-clip-coef, --init, --gae-recompute, "
                                  "--opt, --lr-schedule, --no-adv-norm) apply to PPO training only, not to ") +
                      mode + ".");
    }
    const bool many_nets = c.self_play || c.num_policies > 1u || !c.kl_ref_path.empty();
    if (c.gae_recompute && (c.use_symlog || many_nets)) {
        return refuse("--gae-recompute is not written for --symlog, --self-play, --num-policies or --kl-ref.");
    }
    if (c.opt == OptKind::Muon && many_nets) {
        return refuse("--opt muon is not written for --self-play, --num-policies or --kl-ref.");
    }
    return true;
}

// The learning rate of iteration `it` of `total`. Linear decays to a 2% floor, as the engine always has. Cosine is
// PufferLib's cosine_annealing: from `base` towards `min_ratio * base`, which iteration `total` would reach.
inline float scheduled_lr(float base, LrSchedule schedule, float min_ratio, uint32_t it, uint32_t total) {
    if (schedule == LrSchedule::Cosine) {
        const float  floor = min_ratio * base;
        const double u = static_cast<double>(it) / static_cast<double>(std::max(1u, total));
        return floor + 0.5f * (base - floor) * (1.0f + static_cast<float>(std::cos(M_PI * u)));
    }
    const float frac = 1.0f - static_cast<float>(it) / static_cast<float>(std::max(1u, total));
    return std::max(base * frac, base * 0.02f);
}

// The fused FlashPPO kernel has its own loss; it stands aside when a v2 option changes the loss.
inline bool flash_ppo_allowed(const EngineConfig& c) {
    return !v2_loss_flags_set(c);
}

}  // namespace mp
