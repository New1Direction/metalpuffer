// Free-running bookkeeping for the Admiral parity harness (admiral_core.hpp): finished episodes and where each game
// first diverged.
//
// C++17, so that nvcc and clang++ both compile it.
#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "admiral_compare.hpp"

namespace admp {

// One finished episode, from the game's cumulative log and the rewards the harness summed. admiral.cu's
// gpu_end_episode and gpu_add_log add each episode to the log when it ends: both teams' kills, twice the level, twice
// the advantaged team's kills, both teams' lengths (so twice the ticks), both teams' damage dealt (score), and 2 to
// policy_0_score or policy_1_score for a win, to draw_rate for a draw and to curr_win_rate for a win by the
// advantaged team.
struct Episode {
    int game = 0, end_step = 0, level = 0, ticks = 0, kills = 0, adv_kills = 0;
    int outcome = 0;  // 1 team 0 won, -1 team 1 won, 0 draw (admiral.cu's gpu_kill_outcome)
    int adv_won = 0;
    double return0 = 0, return1 = 0, damage = 0;
};

// One implementation's episodes.
struct EpisodeTrack {
    std::vector<ArefLog> log_seen;
    std::vector<double> ret;  // [game][team], summed rewards since the episode began
    std::vector<Episode> done;

    void begin(int games, const std::vector<ArefLog>& logs) {
        log_seen = logs;
        ret.assign((size_t)games * kTeams, 0.0);
    }

    static Episode from_logs(const ArefLog& a, const ArefLog& b) {
        Episode e;
        e.level = (int)std::lround((b.curr_level - a.curr_level) / 2.0f);
        e.ticks = (int)std::lround((b.episode_length - a.episode_length) / 2.0f);
        e.kills = (int)std::lround(b.kills - a.kills);
        e.adv_kills = (int)std::lround((b.adv_kills - a.adv_kills) / 2.0f);
        e.outcome = b.policy_0_score > a.policy_0_score ? 1 : (b.policy_1_score > a.policy_1_score ? -1 : 0);
        e.adv_won = b.curr_win_rate > a.curr_win_rate ? 1 : 0;
        e.damage = b.score - a.score;
        return e;
    }

    void step(int step, int games, const std::vector<ArefLog>& logs, const float* rewards, const float* terminals) {
        for (int g = 0; g < games; g++) {
            const size_t at = (size_t)g * kTeams;
            ret[at] += rewards[at];
            ret[at + 1] += rewards[at + 1];
            if (terminals[at] == 0.0f) continue;
            Episode e = from_logs(log_seen[(size_t)g], logs[(size_t)g]);
            e.game = g;
            e.end_step = step;
            e.return0 = ret[at];
            e.return1 = ret[at + 1];
            done.push_back(e);
            log_seen[(size_t)g] = logs[(size_t)g];
            ret[at] = ret[at + 1] = 0.0;
        }
    }

    std::string summary_json() const {
        double n = (double)done.size(), ticks = 0, kills = 0, adv_kills = 0, adv_won = 0, draws = 0, wins0 = 0,
               r0 = 0, r1 = 0, dmg = 0;
        long by_level[AREF_NUM_LEVELS + 1] = {0};
        for (const Episode& e : done) {
            ticks += e.ticks;
            kills += e.kills;
            adv_kills += e.adv_kills;
            adv_won += e.adv_won;
            draws += e.outcome == 0;
            wins0 += e.outcome > 0;
            r0 += e.return0;
            r1 += e.return1;
            dmg += e.damage;
            if (e.level >= 1 && e.level <= AREF_NUM_LEVELS) by_level[e.level]++;
        }
        auto mean = [&](double v) { return n > 0 ? v / n : 0.0; };
        char buf[640];
        std::snprintf(buf, sizeof(buf),
                      "{\"episodes\":%zu,\"mean_ticks\":%.17g,\"mean_kills\":%.17g,\"mean_adv_kills\":%.17g,"
                      "\"adv_win_rate\":%.17g,\"draw_rate\":%.17g,\"team0_win_rate\":%.17g,\"mean_return_team0\":%.17g,"
                      "\"mean_return_team1\":%.17g,\"mean_damage\":%.17g,\"episodes_by_level\":[",
                      done.size(), mean(ticks), mean(kills), mean(adv_kills), mean(adv_won), mean(draws),
                      mean(wins0), mean(r0), mean(r1), mean(dmg));
        std::string s = buf;
        for (int l = 1; l <= AREF_NUM_LEVELS; l++) s += (l > 1 ? "," : "") + std::to_string(by_level[l]);
        return s + "]}";
    }

    void write_csv(FILE* f, const char* who) const {
        for (const Episode& e : done) {
            std::fprintf(f, "%s,%d,%d,%d,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g\n", who, e.game, e.end_step, e.level, e.ticks,
                         e.kills, e.adv_kills, e.outcome, e.adv_won, e.return0, e.return1, e.damage);
        }
    }
};

constexpr const char* kEpisodesCsvHeader =
    "impl,game,end_step,level,ticks,kills,adv_kills,outcome,adv_won,return_team0,return_team1,damage\n";

// Where each game first differed from the reference, in two senses: in any value, observations included, and in
// its trajectory (its state, log, rewards or terminals; a different observation alone does not change what happens
// next, as no policy here reads observations). Step -1 is the reset, before the first step. kNever if it did not.
constexpr int kNever = INT_MAX;

inline bool trajectory_differs(const GameDiff& d) {
    return d.state || d.log || d.reward || d.terminal;
}

inline std::vector<Mismatch> trajectory_items(const GameDiff& d) {
    std::vector<Mismatch> out;
    for (const Mismatch& m : d.items) {
        if (m.kind != "obs") out.push_back(m);
    }
    return out;
}

struct FirstPerGame {
    std::vector<int> step;
    std::vector<std::string> group;  // the group of the first differing value

    explicit FirstPerGame(int games) : step((size_t)games, kNever), group((size_t)games) {}

    bool seen(int g) const { return step[(size_t)g] != kNever; }

    void note(int g, int at_step, const std::vector<Mismatch>& items) {
        if (seen(g) || items.empty()) return;
        step[(size_t)g] = at_step;
        group[(size_t)g] = items.front().group;
    }

    // {"games_never_diverged":N,"first_step":{min,p10,median,p90,max} or null,"first_group":{group: games}}
    std::string json() const {
        long never = 0;
        std::vector<int> divs;
        std::vector<std::pair<std::string, long>> by_group;
        for (size_t g = 0; g < step.size(); g++) {
            if (step[g] == kNever) {
                never++;
                continue;
            }
            divs.push_back(step[g]);
            auto it = std::find_if(by_group.begin(), by_group.end(),
                                   [&](const std::pair<std::string, long>& p) { return p.first == group[g]; });
            if (it == by_group.end()) by_group.push_back({group[g], 1});
            else it->second++;
        }
        std::sort(divs.begin(), divs.end());
        std::string s = "{\"games_never_diverged\":" + std::to_string(never) + ",\"first_step\":";
        if (divs.empty()) {
            s += "null";
        } else {
            auto pct = [&](double q) { return std::to_string(divs[(size_t)(q * (double)(divs.size() - 1))]); };
            s += "{\"min\":" + pct(0.0) + ",\"p10\":" + pct(0.1) + ",\"median\":" + pct(0.5) + ",\"p90\":" +
                 pct(0.9) + ",\"max\":" + pct(1.0) + "}";
        }
        s += ",\"first_group\":{";
        for (size_t i = 0; i < by_group.size(); i++) {
            s += (i ? "," : "") + json_str(by_group[i].first) + ":" + std::to_string(by_group[i].second);
        }
        return s + "}}";
    }
};

inline std::string step_or_null(int step) {
    return step == kNever ? "null" : std::to_string(step);
}

}  // namespace admp
