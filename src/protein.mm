#include "metal_ctx.hpp"
#include <sys/stat.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

namespace mp {

namespace {

struct SweepTrial {
    uint32_t id = 0;
    float    lr = 3e-3f;
    float    ent_coef = 0.01f;
    float    clip_coef = 0.2f;
    uint32_t bptt_horizon = 16;
    uint32_t num_minibatches = 4;

    float    ep_return = 0.0f;
    float    peak_return = 0.0f;
    double   wall_sec = 0.0;
    double   total_sps = 0.0;
    bool     had_nan = false;
    bool     pareto = false;
    uint32_t selections = 0;
};

static double rand_normal(Pcg32* rng) {
    double u1 = std::max(1e-12, static_cast<double>(pcg32_uniform(rng)));
    double u2 = static_cast<double>(pcg32_uniform(rng));
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
}

static void update_pareto_frontier(std::vector<SweepTrial>& trials) {
    for (size_t i = 0; i < trials.size(); ++i) {
        if (trials[i].had_nan) {
            trials[i].pareto = false;
            continue;
        }
        bool dominated = false;
        for (size_t j = 0; j < trials.size(); ++j) {
            if (i == j || trials[j].had_nan) continue;
            bool better_or_eq_ret  = trials[j].ep_return >= trials[i].ep_return;
            bool faster_or_eq_time = trials[j].wall_sec  <= trials[i].wall_sec;
            bool strictly_better   = (trials[j].ep_return > trials[i].ep_return) ||
                                     (trials[j].wall_sec  < trials[i].wall_sec);
            if (better_or_eq_ret && faster_or_eq_time && strictly_better) {
                dominated = true;
                break;
            }
        }
        trials[i].pareto = !dominated;
    }
}

static SweepTrial propose_next(
    std::vector<SweepTrial>& history,
    const EngineConfig& base_cfg,
    uint32_t trial_idx,
    Pcg32* rng
) {
    static const uint32_t bptt_choices[3] = {8u, 16u, 32u};
    static const uint32_t mb_choices[3]   = {2u, 4u, 8u};

    SweepTrial next{};
    next.id = trial_idx;

    if (trial_idx == 0) {
        next.lr              = base_cfg.lr;
        next.ent_coef        = base_cfg.ent_coef;
        next.clip_coef       = base_cfg.clip_coef;
        next.bptt_horizon    = base_cfg.bptt_horizon;
        next.num_minibatches = base_cfg.num_minibatches;
        return next;
    }

    if (trial_idx < 3 || history.empty()) {
        // Exploratory log-uniform / uniform samples
        next.lr              = static_cast<float>(std::exp(std::log(4e-4) + pcg32_uniform(rng) * (std::log(8e-3) - std::log(4e-4))));
        next.ent_coef        = static_cast<float>(std::exp(std::log(1e-3) + pcg32_uniform(rng) * (std::log(4e-2) - std::log(1e-3))));
        next.clip_coef       = 0.12f + pcg32_uniform(rng) * 0.18f;
        next.bptt_horizon    = bptt_choices[pcg32_bounded(rng, 3u)];
        next.num_minibatches = mb_choices[pcg32_bounded(rng, 3u)];
        return next;
    }

    // UCB selection biased toward the Pareto frontier (maximize return, minimize wall time)
    float min_ret = 1e9f, max_ret = -1e9f;
    double min_t = 1e9, max_t = 0.0;
    for (const auto& tr : history) {
        if (tr.had_nan) continue;
        min_ret = std::min(min_ret, tr.ep_return);
        max_ret = std::max(max_ret, tr.ep_return);
        min_t   = std::min(min_t,   tr.wall_sec);
        max_t   = std::max(max_t,   tr.wall_sec);
    }
    double ret_span = std::max(1e-4, static_cast<double>(max_ret - min_ret));
    double t_span   = std::max(1e-4, max_t - min_t);

    size_t best_idx = 0;
    double best_ucb = -1e18;
    double log_n = std::log(static_cast<double>(history.size()) + 1.0);
    for (size_t i = 0; i < history.size(); ++i) {
        const auto& tr = history[i];
        if (tr.had_nan) continue;
        double norm_ret  = (static_cast<double>(tr.ep_return) - min_ret) / ret_span;
        double norm_time = (tr.wall_sec - min_t) / t_span;
        double bonus     = tr.pareto ? 0.25 : 0.0;
        double explore   = 0.45 * std::sqrt(log_n / static_cast<double>(tr.selections + 1u));
        double ucb       = norm_ret - 0.15 * norm_time + bonus + explore;
        if (ucb > best_ucb) {
            best_ucb = ucb;
            best_idx = i;
        }
    }

    history[best_idx].selections += 1u;
    const SweepTrial& parent = history[best_idx];
    next.lr              = parent.lr;
    next.ent_coef        = parent.ent_coef;
    next.clip_coef       = parent.clip_coef;
    next.bptt_horizon    = parent.bptt_horizon;
    next.num_minibatches = parent.num_minibatches;

    // Mutate continuous and discrete parameters
    next.lr = static_cast<float>(std::clamp(
        parent.lr * std::exp(0.35 * rand_normal(rng)), 2e-4, 1.5e-2));
    next.ent_coef = static_cast<float>(std::clamp(
        parent.ent_coef * std::exp(0.45 * rand_normal(rng)), 5e-4, 8e-2));
    next.clip_coef = static_cast<float>(std::clamp(
        parent.clip_coef + 0.04 * rand_normal(rng), 0.08, 0.35));

    if (pcg32_uniform(rng) < 0.35f) {
        next.bptt_horizon = bptt_choices[pcg32_bounded(rng, 3u)];
    }
    if (pcg32_uniform(rng) < 0.35f) {
        next.num_minibatches = mb_choices[pcg32_bounded(rng, 3u)];
    }
    return next;
}

} // namespace

static std::string sweep_env_label(const EngineConfig& cfg) {
    if (!cfg.env_lib_path.empty() || !cfg.env_metal_path.empty()) {
        const std::string& p = !cfg.env_lib_path.empty() ? cfg.env_lib_path : cfg.env_metal_path;
        size_t sl = p.find_last_of('/');
        std::string base = (sl == std::string::npos) ? p : p.substr(sl + 1);
        size_t dot = base.find_last_of('.');
        return (dot == std::string::npos) ? base : base.substr(0, dot);
    }
    return get_env_spec(cfg.env).name;
}

int run_protein_sweep(const MetalCtx& ctx, const EngineConfig& base_cfg, uint32_t num_trials) {
    const std::string env_label = sweep_env_label(base_cfg);
    ::mkdir("sweeps", 0755);
    std::string log_path = std::string("sweeps/") + env_label + "_results.jsonl";

    std::printf("\n====================================================================\n");
    std::printf("  metalpuffer Protein-lite Pareto Sweeper | env=%s | trials=%u\n",
                env_label.c_str(), num_trials);
    std::printf("  Logging trials to: %s\n", log_path.c_str());
    std::printf("====================================================================\n");

    Pcg32 rng;
    pcg32_seed(&rng, base_cfg.seed ^ 0x517CC1B727220A95ULL, 4242ULL);
    std::vector<SweepTrial> history;
    history.reserve(num_trials);

    for (uint32_t t = 0; t < num_trials; ++t) {
        SweepTrial cand = propose_next(history, base_cfg, t, &rng);

        EngineConfig cfg = base_cfg;
        cfg.lr              = cand.lr;
        cfg.ent_coef        = cand.ent_coef;
        cfg.clip_coef       = cand.clip_coef;
        cfg.bptt_horizon    = cand.bptt_horizon;
        cfg.num_minibatches = cand.num_minibatches;
        cfg.seed            = base_cfg.seed + t * 101ULL;
        cfg.quiet           = true;
        cfg.no_tui          = true;
        cfg.web_port        = 0;

        std::printf("[Trial %2u/%u] lr=%.2e ent=%.2e clip=%.2f bptt=%2u mb=%u ... ",
                    t + 1u, num_trials, cand.lr, cand.ent_coef, cand.clip_coef,
                    cand.bptt_horizon, cand.num_minibatches);
        std::fflush(stdout);

        TrainResult res = run_ppo_training(ctx, cfg);
        cand.ep_return   = res.final_metrics.ep_return;
        cand.peak_return = res.peak_ep_return;
        cand.wall_sec    = res.final_metrics.elapsed_sec;
        cand.total_sps   = res.final_metrics.total_sps;
        cand.had_nan     = res.final_metrics.had_nan;

        std::printf("ret=%6.3f | peak=%6.3f | time=%5.2fs | sps=%.0f%s\n",
                    cand.ep_return, cand.peak_return, cand.wall_sec, cand.total_sps,
                    cand.had_nan ? " [NaN]" : "");

        history.push_back(cand);
        update_pareto_frontier(history);

        // Append JSONL record
        std::ofstream jf(log_path, std::ios::app);
        if (jf.is_open()) {
            char line[512];
            std::snprintf(line, sizeof(line),
                "{\"trial\":%u,\"env\":\"%s\",\"lr\":%.6g,\"ent_coef\":%.6g,\"clip_coef\":%.4f,"
                "\"bptt_horizon\":%u,\"num_minibatches\":%u,\"ep_return\":%.5f,\"peak_return\":%.5f,"
                "\"wall_sec\":%.4f,\"total_sps\":%.1f,\"had_nan\":%s}\n",
                cand.id, env_label.c_str(), cand.lr, cand.ent_coef, cand.clip_coef,
                cand.bptt_horizon, cand.num_minibatches, cand.ep_return, cand.peak_return,
                cand.wall_sec, cand.total_sps, cand.had_nan ? "true" : "false");
            jf << line;
        }
    }

    std::printf("\n--- Pareto Frontier (Wall Time vs Episode Return) ---\n");
    std::printf("%-6s %-10s %-10s %-7s %-6s %-4s %-9s %-8s %-10s\n",
                "Trial", "LR", "EntCoef", "Clip", "BPTT", "MB", "EpRet", "Time(s)", "SPS");

    const SweepTrial* best_ret = nullptr;
    for (const auto& tr : history) {
        if (tr.pareto) {
            std::printf("%-6u %-10.2e %-10.2e %-7.3f %-6u %-4u %-9.3f %-8.2f %-10.0f *\n",
                        tr.id + 1u, tr.lr, tr.ent_coef, tr.clip_coef,
                        tr.bptt_horizon, tr.num_minibatches, tr.ep_return, tr.wall_sec, tr.total_sps);
            if (!best_ret || tr.ep_return > best_ret->ep_return) {
                best_ret = &tr;
            }
        }
    }

    if (best_ret) {
        std::printf("\nBest Pareto-Optimal Config:\n");
        std::printf("  ./metalpuffer --env %s --backend %s --num-envs %u --bptt %u "
                    "--minibatches %u --lr %.4g --ent-coef %.4g --clip-coef %.3f --total-steps %llu\n\n",
                    env_label.c_str(),
                    (base_cfg.backend == BackendType::GPU) ? "gpu" : "cpu",
                    base_cfg.num_envs, best_ret->bptt_horizon, best_ret->num_minibatches,
                    best_ret->lr, best_ret->ent_coef, best_ret->clip_coef,
                    static_cast<unsigned long long>(base_cfg.total_steps));
    }
    return 0;
}

} // namespace mp
