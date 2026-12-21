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
           c.opt != OptKind::AdamW || !c.muon_input_gains.empty() || c.lr_schedule != LrSchedule::Linear || !c.adv_norm;
}

// True when an option changes the PPO loss or its update, which FlashPPO and the CPU share compute themselves. The
// reward clamp (in the advantage kernel), the init (on the host) and the schedule (it only sets the rate) are
// outside them.
inline bool v2_loss_flags_set(const EngineConfig& c) {
    return c.vf_clip_coef > 0.0f || c.gae_recompute || c.opt != OptKind::AdamW || !c.adv_norm || c.hl_gauss;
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
    if (!c.muon_input_gains.empty() && (c.opt != OptKind::Muon || c.backend == BackendType::CPU)) {
        return refuse("--muon-input-gains requires --opt muon and the GPU backend.");
    }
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

// False, with the reason, when a v2 speed option is set on a mode that does not implement it. The network's shape
// is checked where the network exists (ppo.mm), with fused_rollout_shape_note() and fused_train_shape_note().
inline bool v2_speed_flags_supported(const EngineConfig& c, std::string* why) {
    if (!c.m4_maxout && !c.fused_rollout && !c.fused_env_rollout && !c.fused_train_fwd && !c.fused_train_bwd &&
        !c.fused_gather && !c.fused_scan && !c.fused_heads && !c.cpu_mingru && !c.use_bf16 && !c.hl_gauss &&
        !c.vtrace_lag && !c.rms_norm) return true;
    const char* mode = (c.algo == "td3")               ? "FastTD3 (--algo td3)"
                     : !c.bc_demo_path.empty()         ? "behaviour cloning (--bc)"
                     : c.eval_mode                     ? "evaluation (--eval)"
                     : c.backend == BackendType::CPU   ? "the CPU backend"
                                                       : nullptr;
    if (mode == nullptr) return true;
    if (why != nullptr) {
        const char* flag = c.m4_maxout         ? "--m4-maxout"
                         : c.rms_norm          ? "--rms-norm"
                         : c.vtrace_lag        ? "--vtrace-lag"
                         : c.hl_gauss          ? "--hl-gauss"
                         : c.use_bf16          ? "--bf16"
                         : c.fused_env_rollout ? "--fused-env-rollout"
                         : c.fused_rollout     ? "--fused-rollout"
                         : c.fused_train_fwd ? "--fused-train-fwd"
                         : c.fused_train_bwd ? "--fused-train-bwd"
                         : c.fused_scan      ? "--fused-scan"
                         : c.fused_heads     ? "--fused-heads"
                         : c.cpu_mingru      ? "--cpu-mingru"
                                             : "--fused-gather";
        *why = std::string(flag) + " applies to PPO training on the GPU only, not to " + mode + ".";
    }
    return false;
}

inline std::string fused_rollout_shape_note() {
    return "--fused-rollout is written for the MinGRU network of hidden size 32 in 16-bit floats with the plain "
           "encoder, not for other sizes, MLPs, conv or entity networks.";
}

// For --fused-train-fwd and --fused-train-bwd, which apply to the same networks.
inline std::string fused_train_shape_note(const char* flag) {
    return std::string(flag) + " is written for the MinGRU network of hidden size 32 in 16-bit floats with the plain "
           "encoder and sequences of 8, 16, 32 or 64 steps (--bptt), trained by the Metal kernels, not by MPS.";
}
inline std::string fused_train_fwd_shape_note() { return fused_train_shape_note("--fused-train-fwd"); }
inline std::string fused_train_bwd_shape_note() { return fused_train_shape_note("--fused-train-bwd"); }

inline std::string fused_heads_shape_note() {
    return "--fused-heads needs --fused-train-fwd or --fused-scan on a shared-critic discrete/multidiscrete MinGRU "
           "network of hidden size 32 with up to 8 action outputs (without --kl-ref).";
}

inline std::string hl_gauss_shape_note() {
    return "--hl-gauss is written for FP16 shared-critic discrete/multidiscrete MinGRU networks of hidden size 32 "
           "(8, 16, 32 or 64 --bptt steps, up to 8 action outputs, without --bf16, --symlog, --self-play or --kl-ref).";
}

inline std::string rms_norm_shape_note() {
    return "--rms-norm is written for FP16 shared-critic discrete/multidiscrete MinGRU networks of hidden size 32 "
           "with 1..4 layers (8, 16, 32 or 64 --bptt steps, up to 8 action outputs, without --bf16 or --kl-ref).";
}

// --fused-gather moves the gather of observations into the fused forward, so it needs that kernel and the plain
// copy the gather would have been: half-float observations, no running normalisation, one policy.
inline std::string fused_gather_note() {
    return "--fused-gather needs --fused-train-fwd, and is written for one policy whose observations are stored as "
           "16-bit floats without --obs-rms, not for --self-play, --num-policies or --kl-ref.";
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

// FlashPPO and CpuPpo natively implement --vf-clip-coef, --no-adv-norm, --gae-recompute and --opt muon; only
// distributional --hl-gauss and --bf16 use the dedicated MinGRU/unfused training kernels.
inline bool flash_ppo_allowed(const EngineConfig& c) {
    return !c.hl_gauss && !c.use_bf16;
}

}  // namespace mp
