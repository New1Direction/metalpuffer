// Runs the Admiral reference (PufferLib's admiral.cu under the host CUDA emulation) with one action policy and
// prints a JSON report: episodes and outcomes by curriculum level, rewards, and whether upstream's device-wide
// curriculum (mastered level, mastery win count, games played, each env's level) changed during the run.
//
// Run from the repository root:
//   bench/cross-platform/build/admiral_ref_run --policy random --agents 4096 --steps 256
// Upstream advances the curriculum for all envs at once, so a port that holds the level fixed can only be compared
// with it over a run in which nothing under "curriculum" changes.
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "admiral_policy.h"  // static inline C; admiral_ref.h declares the reference with C linkage

namespace {

constexpr int kFullKillLevels = 7;   // admiral.h FULL_KILL_LEVELS (== FLAWLESS_LEVELS)
constexpr int kShipsPerTeam = AREF_SHIPS_PER_TEAM;

struct Opts {
    int policy = AREF_POLICY_RANDOM;
    int agents = 4096;  // admiral.ini [vec] total_agents
    int steps = 256;
    uint64_t seed = 1;
    std::string default_ini = "bench/cross-platform/reference/pufferlib/config/default.ini";
    std::string env_ini = "bench/cross-platform/reference/pufferlib/config/admiral.ini";
};

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "admiral_ref_run: %s\n", msg.c_str());
    std::exit(2);
}

Opts parse(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value for " + a);
            return argv[++i];
        };
        if (a == "--policy") {
            std::string p = next();
            o.policy = -1;
            for (int k = 0; k < AREF_POLICY_KINDS; k++) {
                if (p == AREF_POLICY_NAMES[k]) o.policy = k;
            }
            if (o.policy < 0) die("--policy must be random, sticky or purposeful");
        } else if (a == "--agents") {
            o.agents = std::atoi(next().c_str());
        } else if (a == "--steps") {
            o.steps = std::atoi(next().c_str());
        } else if (a == "--seed") {
            o.seed = std::strtoull(next().c_str(), nullptr, 10);
        } else if (a == "--default-ini") {
            o.default_ini = next();
        } else if (a == "--env-ini") {
            o.env_ini = next();
        } else {
            die("unknown option " + a);
        }
    }
    if (o.agents < 2 || o.agents % 2 != 0) die("--agents must be a positive even number");
    if (o.steps < 0) die("--steps must not be negative");
    return o;
}

struct LevelTally {
    long episodes = 0, adv_wins = 0, mastery_wins = 0, draws = 0;
    double ticks = 0.0;  // physics ticks per episode (Log.episode_length counts them once per team)
};

struct CurriculumTrack {
    ArefCurriculum start{}, now{};
    int first_mastered_change_step = -1;
    int num_wins_max = 0;
    int first_level_change_step = -1;
    long envs_level_changed = 0;
};

// Outcome of the episode that ended at this step, from the change in the env's cumulative Log.
void tally_episode(const ArefLog& d, std::vector<LevelTally>& by_level, long& team0_wins, long& team1_wins) {
    const int level = (int)(d.curr_level / 2.0f + 0.5f);
    if (level < 1 || level > AREF_NUM_LEVELS) die("episode with an impossible level");
    LevelTally& t = by_level[level];
    const bool won = d.curr_win_rate > 0.0f;  // the advantaged team won
    const int kills_adv = (int)(d.adv_kills / 2.0f + 0.5f);
    const int kills_other = (int)(d.kills + 0.5f) - kills_adv;
    const bool mastery = level <= kFullKillLevels ? won && kills_adv == kShipsPerTeam && kills_other == 0 : won;
    t.episodes++;
    t.adv_wins += won;
    t.mastery_wins += mastery;
    t.draws += d.draw_rate > 0.0f;
    t.ticks += d.episode_length / 2.0f;
    team0_wins += d.policy_0_score > 0.0f;
    team1_wins += d.policy_1_score > 0.0f;
}

ArefLog log_delta(const ArefLog& a, const ArefLog& b) {
    return ArefLog{a.kills - b.kills, a.adv_kills - b.adv_kills, a.episode_return - b.episode_return,
                   a.episode_length - b.episode_length, a.score - b.score, a.policy_0_score - b.policy_0_score,
                   a.policy_1_score - b.policy_1_score, a.draw_rate - b.draw_rate, a.curr_level - b.curr_level,
                   a.curr_win_rate - b.curr_win_rate, a.curr_mastered_level - b.curr_mastered_level, a.n - b.n};
}

std::string report(const Opts& o, int games, const std::vector<LevelTally>& by_level, long team0_wins,
                   long team1_wins, const double reward_sum[2], const CurriculumTrack& c) {
    long episodes = 0, adv_wins = 0, mastery_wins = 0, draws = 0;
    for (const LevelTally& t : by_level) {
        episodes += t.episodes;
        adv_wins += t.adv_wins;
        mastery_wins += t.mastery_wins;
        draws += t.draws;
    }
    const double steps_per_team = (double)games * o.steps;
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
        "{\"tool\":\"admiral_ref_run\",\"reference\":\"admiral.cu, host CUDA emulation, -ffp-contract=off\","
        "\"policy\":\"%s\",\"agents\":%d,\"games\":%d,\"steps\":%d,\"seed\":%" PRIu64 ",\"agent_transitions\":%ld,"
        "\"episodes\":%ld,\"draws\":%ld,\"team0_wins\":%ld,\"team1_wins\":%ld,\"adv_wins\":%ld,\"mastery_wins\":%ld,"
        "\"mean_reward_per_step\":{\"team0\":%.6g,\"team1\":%.6g},\"by_level\":{",
        AREF_POLICY_NAMES[o.policy], o.agents, games, o.steps, o.seed, (long)o.agents * o.steps, episodes, draws,
        team0_wins, team1_wins, adv_wins, mastery_wins, reward_sum[0] / steps_per_team,
        reward_sum[1] / steps_per_team);
    std::string s = buf;
    bool first = true;
    for (int level = 1; level <= AREF_NUM_LEVELS; level++) {
        const LevelTally& t = by_level[level];
        if (!t.episodes) continue;
        std::snprintf(buf, sizeof(buf),
            "%s\"%d\":{\"episodes\":%ld,\"adv_wins\":%ld,\"mastery_wins\":%ld,\"draws\":%ld,\"mean_ticks\":%.3f}",
            first ? "" : ",", level, t.episodes, t.adv_wins, t.mastery_wins, t.draws, t.ticks / (double)t.episodes);
        s += buf;
        first = false;
    }
    const bool changed = c.now.mastered_level != c.start.mastered_level || c.envs_level_changed != 0;
    std::snprintf(buf, sizeof(buf),
        "},\"curriculum\":{\"changed\":%s,\"mastered_level_start\":%d,\"mastered_level_end\":%d,"
        "\"first_mastered_change_step\":%d,\"num_wins_max\":%d,\"num_wins_end\":%d,\"total_games_end\":%d,"
        "\"envs_level_changed\":%ld,\"first_level_change_step\":%d}}\n",
        changed ? "true" : "false", c.start.mastered_level, c.now.mastered_level, c.first_mastered_change_step,
        c.num_wins_max, c.now.num_wins, c.now.total_games, c.envs_level_changed, c.first_level_change_step);
    return s + buf;
}

}  // namespace

int main(int argc, char** argv) {
    const Opts o = parse(argc, argv);
    if (aref_create(o.agents, o.default_ini.c_str(), o.env_ini.c_str()) != 0) die("reference creation failed");
    aref_reset();
    const int games = aref_num_games();

    std::vector<ArefState> st((size_t)games);
    std::vector<int> level0((size_t)games);
    std::vector<char> level_changed((size_t)games, 0);
    std::vector<ArefLog> log_prev((size_t)games);
    for (int g = 0; g < games; g++) {
        aref_get_state(g, &st[(size_t)g]);
        aref_get_log(g, &log_prev[(size_t)g]);
        level0[(size_t)g] = st[(size_t)g].curr_level;
    }
    CurriculumTrack c;
    aref_get_curriculum(&c.start);
    c.now = c.start;
    c.num_wins_max = c.start.num_wins;

    std::vector<float> actions((size_t)o.agents * AREF_NUM_ATNS), prev(actions.size(), 0.0f);
    std::vector<LevelTally> by_level(AREF_NUM_LEVELS + 1);
    long team0_wins = 0, team1_wins = 0;
    double reward_sum[2] = {0.0, 0.0};
    for (int step = 0; step < o.steps; step++) {
        for (int g = 0; g < games; g++) {
            for (int team = 0; team < AREF_N_TEAMS; team++) {
                const size_t at = ((size_t)g * AREF_N_TEAMS + (size_t)team) * AREF_NUM_ATNS;
                aref_policy_team(o.policy, o.seed, g, team, step, &st[(size_t)g], &actions[at], &prev[at]);
            }
        }
        if (aref_step(actions.data()) != 0) die("the reference rejected the actions");
        const float* rew = aref_rewards();
        const float* term = aref_terminals();
        for (int g = 0; g < games; g++) {
            reward_sum[0] += rew[2 * g];
            reward_sum[1] += rew[2 * g + 1];
            aref_get_state(g, &st[(size_t)g]);
            if (term[2 * g] != 0.0f) {
                ArefLog now;
                aref_get_log(g, &now);
                tally_episode(log_delta(now, log_prev[(size_t)g]), by_level, team0_wins, team1_wins);
                log_prev[(size_t)g] = now;
            }
            if (st[(size_t)g].curr_level != level0[(size_t)g] && !level_changed[(size_t)g]) {
                level_changed[(size_t)g] = 1;
                c.envs_level_changed++;
                if (c.first_level_change_step < 0) c.first_level_change_step = step;
            }
        }
        aref_get_curriculum(&c.now);
        if (c.now.num_wins > c.num_wins_max) c.num_wins_max = c.now.num_wins;
        if (c.now.mastered_level != c.start.mastered_level && c.first_mastered_change_step < 0) {
            c.first_mastered_change_step = step;
        }
    }
    std::fputs(report(o, games, by_level, team0_wins, team1_wins, reward_sum, c).c_str(), stdout);
    aref_destroy();
    return 0;
}
