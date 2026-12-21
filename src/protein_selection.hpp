#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace mp::protein {

// Shared by the original sequential Protein sweep and the parallel
// learner search. A trial supplies ep_return, wall_sec, had_nan,
// pareto and selections. Selection never touches a model or its state.
template<class Trial>
inline void update_pareto_frontier(std::vector<Trial>& trials) {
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

template<class Trial>
inline size_t select_parent(std::vector<Trial>& history) {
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
    return best_idx;
}

} // namespace mp::protein
