#pragma once
// The command line of the v2 learning options (bench/v2/PLAN.md).
#include "metal_ctx.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace mp {

enum class FlagParse { Unknown, Ok, Error };

// The index of `text` among a flag's two values, or -1 after saying what the flag needs.
inline int choice_of(const char* flag, const std::string& text, const char* first, const char* second) {
    if (text == first) return 0;
    if (text == second) return 1;
    std::fprintf(stderr, "%s needs %s or %s, not %s\n", flag, first, second, text.c_str());
    return -1;
}

// A flag's number when `ok(value)` holds; otherwise says what the flag needs and returns false.
template <typename Ok>
bool number_of(const char* flag, const char* text, const char* needs, Ok&& ok, float* out) {
    const float value = std::strtof(text, nullptr);
    if (!ok(value)) {
        std::fprintf(stderr, "%s needs %s, not %s\n", flag, needs, text);
        return false;
    }
    *out = value;
    return true;
}

// Parses `a` when it is a v2 learning option, taking its value from `need_val(flag)`. Unknown: not one of them.
template <typename NeedVal>
FlagParse parse_v2_flag(const std::string& a, NeedVal&& need_val, EngineConfig* cfg) {
    const auto done = [](bool ok) { return ok ? FlagParse::Ok : FlagParse::Error; };
    const auto positive = [](float v) { return v > 0.0f; };
    const auto share = [](float v) { return v >= 0.0f && v < 1.0f; };
    if (a == "--clamp-rewards") { cfg->clamp_rewards = true; return FlagParse::Ok; }
    if (a == "--gae-recompute") { cfg->gae_recompute = true; return FlagParse::Ok; }
    if (a == "--no-adv-norm")   { cfg->adv_norm = false;     return FlagParse::Ok; }
    if (a == "--fused-rollout") { cfg->fused_rollout = true; return FlagParse::Ok; }
    if (a == "--fused-env-rollout") { cfg->fused_env_rollout = true; return FlagParse::Ok; }
    if (a == "--fused-train-fwd") { cfg->fused_train_fwd = true; return FlagParse::Ok; }
    if (a == "--fused-train-bwd") { cfg->fused_train_bwd = true; return FlagParse::Ok; }
    if (a == "--fused-gather") { cfg->fused_gather = true; return FlagParse::Ok; }
    if (a == "--fused-scan") { cfg->fused_scan = true; return FlagParse::Ok; }
    if (a == "--fused-heads") { cfg->fused_heads = true; return FlagParse::Ok; }
    if (a == "--cpu-mingru") { cfg->cpu_mingru = true; return FlagParse::Ok; }
    if (a == "--hl-gauss") { cfg->hl_gauss = true; return FlagParse::Ok; }
    if (a == "--vtrace-lag") { cfg->vtrace_lag = true; return FlagParse::Ok; }
    if (a == "--rms-norm") {
        cfg->rms_norm        = true;
        cfg->fused_rollout   = true;
        cfg->fused_train_fwd = true;
        cfg->fused_scan      = true;
        cfg->fused_heads     = true;
        return FlagParse::Ok;
    }
    if (a == "--bf16") {
        cfg->use_bf16      = true;
        cfg->fused_rollout = true;
        cfg->fused_scan    = true;
        cfg->fused_heads   = true;
        return FlagParse::Ok;
    }
    if (a == "--m4-maxout") {
        cfg->m4_maxout         = true;
        cfg->fused_env_rollout = true;
        return FlagParse::Ok;
    }
    if (a == "--init") {
        const int k = choice_of("--init", need_val("--init"), "orthogonal", "uniform");
        if (k >= 0) cfg->init_mode = (k == 1) ? InitMode::Uniform : InitMode::Orthogonal;
        return done(k >= 0);
    }
    if (a == "--opt") {
        const int k = choice_of("--opt", need_val("--opt"), "adamw", "muon");
        if (k >= 0) cfg->opt = (k == 1) ? OptKind::Muon : OptKind::AdamW;
        return done(k >= 0);
    }
    if (a == "--muon-scope") {
        const int k = choice_of("--muon-scope", need_val("--muon-scope"), "all", "trunk");
        if (k >= 0) cfg->muon_scope = (k == 1) ? MuonScope::Trunk : MuonScope::All;
        return done(k >= 0);
    }
    if (a == "--lr-schedule") {
        const int k = choice_of("--lr-schedule", need_val("--lr-schedule"), "linear", "cosine");
        if (k >= 0) cfg->lr_schedule = (k == 1) ? LrSchedule::Cosine : LrSchedule::Linear;
        return done(k >= 0);
    }
    if (a == "--vf-clip-coef") {
        return done(number_of("--vf-clip-coef", need_val("--vf-clip-coef"),
                              "a positive number (a large one, such as 1e30, never clips)", positive,
                              &cfg->vf_clip_coef));
    }
    if (a == "--muon-input-gains") {
        cfg->muon_input_gains = need_val("--muon-input-gains");
        if (!cfg->muon_input_gains.empty()) return FlagParse::Ok;
        std::fprintf(stderr, "--muon-input-gains needs a list of COUNTxGAIN groups\n");
        return FlagParse::Error;
    }
    if (a == "--muon-lr") {
        return done(number_of("--muon-lr", need_val("--muon-lr"), "a positive number", positive, &cfg->muon_lr));
    }
    if (a == "--muon-momentum") {
        return done(number_of("--muon-momentum", need_val("--muon-momentum"), "a number in [0, 1)", share,
                              &cfg->muon_momentum));
    }
    if (a == "--min-lr-ratio") {
        return done(number_of("--min-lr-ratio", need_val("--min-lr-ratio"), "a number in [0, 1)", share,
                              &cfg->min_lr_ratio));
    }
    return FlagParse::Unknown;
}

}  // namespace mp
