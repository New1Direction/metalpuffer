// Comparison part of the Admiral parity harness (admiral_core.hpp): the reference's fields, the comparison of one
// game's transition and of the curriculum, coverage counts, tallies, the first divergence and the mismatch log.
//
// C++17, so that nvcc and clang++ both compile it.
#pragma once

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "admiral_policy.h"

namespace admp {

constexpr int kTeams = AREF_N_TEAMS;
constexpr int kObs = AREF_OBS_SIZE;
constexpr int kAtns = AREF_NUM_ATNS;
constexpr size_t kStateBytes = offsetof(ArefState, mastery_win) + 1;  // ArefState without its tail padding

static_assert(sizeof(ArefShip) == 60 && sizeof(ArefState) == 700 && sizeof(ArefLog) == 48, "reference views");

[[noreturn]] inline void die(const char* msg) {
    std::fprintf(stderr, "admiral_parity: %s\n", msg);
    std::exit(2);
}

// ---- Fields -----------------------------------------------------------------------------------------------------

struct Field {
    std::string name;   // ships[3].x
    std::string group;  // ships.x
    size_t offset;
    char kind;          // f float, i int32, u uint32, b uint8
};

inline std::vector<Field> make_state_fields() {
    static const char* const ship[15] = {"x", "y", "cooldown_left", "cooldown_right", "heading", "health",
                                         "health_old", "rudder", "sail_angle", "speed", "vx", "vy",
                                         "render_shot_heading", "render_shot_ticks", "team_idx"};
    std::vector<Field> f;
    for (int s = 0; s < AREF_NUM_SHIPS; s++) {
        for (int k = 0; k < 15; k++) {
            f.push_back({"ships[" + std::to_string(s) + "]." + ship[k], std::string("ships.") + ship[k],
                         offsetof(ArefState, ships) + (size_t)s * sizeof(ArefShip) + 4u * (size_t)k, k < 13 ? 'f' : 'i'});
        }
    }
    auto team_array = [&](const char* name, size_t off, char kind) {
        for (int t = 0; t < kTeams; t++) {
            f.push_back({std::string(name) + "[" + std::to_string(t) + "]", name, off + 4u * (size_t)t, kind});
        }
    };
    auto one = [&](const char* name, size_t off, char kind) { f.push_back({name, name, off, kind}); };
    team_array("episode_return", offsetof(ArefState, episode_return), 'f');
    team_array("episode_length", offsetof(ArefState, episode_length), 'f');
    team_array("score", offsetof(ArefState, score), 'f');
    one("rng", offsetof(ArefState, rng), 'u');
    one("env_id", offsetof(ArefState, env_id), 'i');
    one("tick", offsetof(ArefState, tick), 'i');
    one("max_ticks", offsetof(ArefState, max_ticks), 'i');
    one("curr_level", offsetof(ArefState, curr_level), 'i');
    one("curr_adv_team", offsetof(ArefState, curr_adv_team), 'i');
    one("next_adv_team", offsetof(ArefState, next_adv_team), 'i');
    one("curr_fire_side", offsetof(ArefState, curr_fire_side), 'i');
    one("curr_side_episodes", offsetof(ArefState, curr_side_episodes), 'i');
    one("curr_wind_sign", offsetof(ArefState, curr_wind_sign), 'i');
    team_array("team_kills", offsetof(ArefState, team_kills), 'i');
    one("spawn_bearing", offsetof(ArefState, spawn_bearing), 'f');
    one("spawn_rotation", offsetof(ArefState, spawn_rotation), 'f');
    one("spawn_spacing", offsetof(ArefState, spawn_spacing), 'f');
    one("damage_mult", offsetof(ArefState, damage_mult), 'f');
    one("wind_vx", offsetof(ArefState, wind_vx), 'f');
    one("wind_vy", offsetof(ArefState, wind_vy), 'f');
    one("episode_ended", offsetof(ArefState, episode_ended), 'b');
    one("mastery_win", offsetof(ArefState, mastery_win), 'b');
    return f;
}

inline std::vector<Field> make_log_fields() {
    static const char* const names[12] = {"kills", "adv_kills", "episode_return", "episode_length", "score",
                                          "policy_0_score", "policy_1_score", "draw_rate", "curr_level",
                                          "curr_win_rate", "curr_mastered_level", "n"};
    std::vector<Field> f;
    for (int k = 0; k < 12; k++) {
        f.push_back({std::string("log.") + names[k], std::string("log.") + names[k], 4u * (size_t)k, 'f'});
    }
    return f;
}

inline std::vector<Field> make_curriculum_fields() {
    std::vector<Field> f;
    for (int e = 0; e < AREF_MASTERY_ENVS; e++) {
        f.push_back({"curriculum.wins[" + std::to_string(e) + "]", "curriculum.wins",
                     offsetof(ArefCurriculum, wins) + (size_t)e, 'b'});
    }
    for (int s = 0; s < AREF_NUM_LEVELS * AREF_ENVS_PER_LEVEL; s++) {
        f.push_back({"curriculum.level_wins[" + std::to_string(s) + "]", "curriculum.level_wins",
                     offsetof(ArefCurriculum, level_wins) + (size_t)s, 'b'});
    }
    f.push_back({"curriculum.num_wins", "curriculum.num_wins", offsetof(ArefCurriculum, num_wins), 'i'});
    f.push_back({"curriculum.mastered_level", "curriculum.mastered_level", offsetof(ArefCurriculum, mastered_level), 'i'});
    f.push_back({"curriculum.total_games", "curriculum.total_games", offsetof(ArefCurriculum, total_games), 'i'});
    return f;
}

inline const std::vector<Field>& state_fields() {
    static const std::vector<Field> f = make_state_fields();
    return f;
}
inline const std::vector<Field>& log_fields() {
    static const std::vector<Field> f = make_log_fields();
    return f;
}
// Subnormal floats: Apple GPUs flush them to zero and CUDA keeps them (--ref-ftz). A run without any says that choice
// could not have mattered to its stored values.
inline bool has_subnormal(const float* v, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (std::fpclassify(v[i]) == FP_SUBNORMAL) return true;
    }
    return false;
}

inline bool state_has_subnormal(const ArefState& s) {
    for (const Field& f : state_fields()) {
        float v;
        std::memcpy(&v, reinterpret_cast<const char*>(&s) + f.offset, sizeof v);
        if (f.kind == 'f' && std::fpclassify(v) == FP_SUBNORMAL) return true;
    }
    return false;
}

inline const std::vector<Field>& curriculum_fields() {
    static const std::vector<Field> f = make_curriculum_fields();
    return f;
}

inline uint32_t field_bits(const void* base, const Field& f) {
    const unsigned char* p = static_cast<const unsigned char*>(base) + f.offset;
    if (f.kind == 'b') return *p;
    uint32_t u;
    std::memcpy(&u, p, sizeof(u));
    return u;
}

inline float bits_float(uint32_t u) {
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

inline uint32_t float_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

// Distance in units in the last place, on a line where +0 and -0 meet (so they are 0 apart, though their bits differ).
inline int64_t ulp_distance(float a, float b) {
    auto ord = [](float x) -> int64_t {
        uint32_t u = float_bits(x);
        return (u & 0x80000000u) ? -(int64_t)(u & 0x7fffffffu) : (int64_t)u;
    };
    int64_t d = ord(a) - ord(b);
    return d < 0 ? -d : d;
}

inline std::string fmt_value(uint32_t bits, char kind) {
    char buf[64];
    if (kind == 'f') std::snprintf(buf, sizeof(buf), "%.9g", bits_float(bits));
    else if (kind == 'i') std::snprintf(buf, sizeof(buf), "%d", (int32_t)bits);
    else std::snprintf(buf, sizeof(buf), "%u", bits);
    std::string s = buf;
    if (s == "nan" || s == "-nan" || s == "inf" || s == "-inf") s = "\"" + s + "\"";
    return s;
}

// Observation index k of one team's 188 (admiral.h's layout): its name and group.
inline const char* obs_group(int k) {
    if (k < 3) return "obs.global";
    if (k < 113) return "obs.ships";
    if (k < 163) return "obs.relative";
    return "obs.sail";
}

inline std::string obs_name(int team, int k) {
    static const char* const ship[11] = {"x", "y", "vx", "vy", "health", "cooldown_left", "cooldown_right",
                                         "rudder", "sail_angle", "heading_cos", "heading_sin"};
    static const char* const sail[5] = {"apparent_forward", "apparent_lateral", "speed", "drive", "incidence"};
    char buf[96];
    if (k == 0) std::snprintf(buf, sizeof(buf), "obs[%d][0].tick", team);
    else if (k < 3) std::snprintf(buf, sizeof(buf), "obs[%d][%d].wind_%s", team, k, k == 1 ? "x" : "y");
    else if (k < 113) std::snprintf(buf, sizeof(buf), "obs[%d][%d].ship%d.%s", team, k, (k - 3) / 11, ship[(k - 3) % 11]);
    else if (k < 163) std::snprintf(buf, sizeof(buf), "obs[%d][%d].pair%d.%s", team, k, (k - 113) / 2,
                                    (k - 113) % 2 ? "lateral" : "forward");
    else std::snprintf(buf, sizeof(buf), "obs[%d][%d].sail%d.%s", team, k, (k - 163) / 5, sail[(k - 163) % 5]);
    return buf;
}

inline std::string json_str(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}

// ---- One game's comparison ----------------------------------------------------------------------------------------

struct Mismatch {
    std::string kind;   // state, log, obs, reward, terminal, curriculum
    std::string name;   // field name
    std::string group;
    std::string ref, impl;
    int64_t ulp = -1;   // float fields only
};

// What one game's transition showed. Every differing value is listed.
struct GameDiff {
    std::vector<Mismatch> items;
    bool state = false, log = false, obs = false, reward = false, terminal = false;
    bool any() const { return state || log || obs || reward || terminal; }
};

inline void diff_fields(const void* ref, const void* impl, const std::vector<Field>& fields, const char* kind,
                        std::vector<Mismatch>& out) {
    for (const Field& f : fields) {
        uint32_t a = field_bits(ref, f), b = field_bits(impl, f);
        if (a == b) continue;
        Mismatch m{kind, f.name, f.group, fmt_value(a, f.kind), fmt_value(b, f.kind)};
        if (f.kind == 'f') m.ulp = ulp_distance(bits_float(a), bits_float(b));
        out.push_back(m);
    }
}

inline void diff_floats(const float* ref, const float* impl, int n, const char* kind, int team_base,
                        std::vector<Mismatch>& out) {
    for (int k = 0; k < n; k++) {
        if (float_bits(ref[k]) == float_bits(impl[k])) continue;
        Mismatch m;
        m.kind = kind;
        if (std::strcmp(kind, "obs") == 0) {
            m.name = obs_name(team_base + k / kObs, k % kObs);
            m.group = obs_group(k % kObs);
        } else {
            m.name = std::string(kind) + "[" + std::to_string(team_base + k) + "]";
            m.group = kind;
        }
        m.ref = fmt_value(float_bits(ref[k]), 'f');
        m.impl = fmt_value(float_bits(impl[k]), 'f');
        m.ulp = ulp_distance(ref[k], impl[k]);
        out.push_back(m);
    }
}

// The comparison of game g's transition. ADMP_MUTANT_NO_DIVERGENCE_CHECK builds a mutant whose check sees
// nothing; tests/test_admiral_parity.py uses it to show that its tests fail when the check is disabled.
template <typename M>
GameDiff compare_game(int g, M& m) {
    GameDiff d;
#ifndef ADMP_MUTANT_NO_DIVERGENCE_CHECK
    ArefState rs;
    ArefLog rl;
    aref_get_state(g, &rs);
    aref_get_log(g, &rl);
    const ArefState& ms = m.st(g);
    const ArefLog& ml = m.log(g);
    const size_t at = (size_t)g * kTeams;
    const float* ro = aref_obs() + at * kObs;
    const float* mo = m.obs() + at * kObs;
    d.state = std::memcmp(&rs, &ms, kStateBytes) != 0;
    d.log = std::memcmp(&rl, &ml, sizeof(ArefLog)) != 0;
    d.obs = std::memcmp(ro, mo, sizeof(float) * kTeams * kObs) != 0;
    d.reward = std::memcmp(aref_rewards() + at, m.rewards() + at, sizeof(float) * kTeams) != 0;
    d.terminal = std::memcmp(aref_terminals() + at, m.terminals() + at, sizeof(float) * kTeams) != 0;
    if (!d.any()) return d;
    if (d.state) diff_fields(&rs, &ms, state_fields(), "state", d.items);
    if (d.log) diff_fields(&rl, &ml, log_fields(), "log", d.items);
    if (d.obs) diff_floats(ro, mo, kTeams * kObs, "obs", 0, d.items);
    if (d.reward) diff_floats(aref_rewards() + at, m.rewards() + at, kTeams, "reward", 0, d.items);
    if (d.terminal) diff_floats(aref_terminals() + at, m.terminals() + at, kTeams, "terminal", 0, d.items);
#else
    (void)g;
    (void)m;
#endif
    return d;
}

template <typename M>
std::vector<Mismatch> compare_curriculum(M& m) {
    std::vector<Mismatch> out;
#ifndef ADMP_MUTANT_NO_DIVERGENCE_CHECK
    ArefCurriculum rc;
    aref_get_curriculum(&rc);
    diff_fields(&rc, &m.curriculum(), curriculum_fields(), "curriculum", out);
#else
    (void)m;
#endif
    return out;
}

inline std::string mismatch_json(const Mismatch& m) {
    std::string s = "{\"kind\":" + json_str(m.kind) + ",\"field\":" + json_str(m.name) + ",\"ref\":" + m.ref +
                    ",\"impl\":" + m.impl;
    if (m.ulp >= 0) s += ",\"ulp\":" + std::to_string(m.ulp);
    return s + "}";
}

// ---- Coverage: which rules a run reached, counted from the reference's transitions ----------------------------

enum {
    COV_EPISODE_END, COV_TIMEOUT_END, COV_KILL_END, COV_LEVEL_CHANGE, COV_SHOT, COV_DAMAGE, COV_KILL, COV_WALL_HIT,
    COV_DEAD_SHIP_STEP, COV_MASTERED_LEVEL_UP, COV_N
};
inline const char* const COV_NAMES[COV_N] = {"episode_end", "timeout_end", "kill_end", "level_change",
                                              "shot_fired", "enemy_damaged", "kill", "wall_hit",
                                              "dead_ship_steps", "mastered_level_up"};

// One game's transition from pre to post (reference values). A wall hit (admiral.cu gpu_step: a ship clamped back
// into the arena is stopped and loses 0.25 health) is counted as a live ship left on an edge, stopped, with less
// health than before the step.
inline void count_coverage(const ArefState& pre, const ArefState& post, const ArefLog& log_pre,
                           const ArefLog& log_post, float terminal, int width, int height, long* cov) {
    if (terminal != 0.0f) {
        cov[COV_EPISODE_END]++;
        if (pre.tick + 1 > pre.max_ticks) cov[COV_TIMEOUT_END]++;
        else cov[COV_KILL_END]++;
        if (post.curr_level != pre.curr_level) cov[COV_LEVEL_CHANGE]++;
        // The log took the episode's kills; those before this step were counted when they happened.
        cov[COV_KILL] += std::lround(log_post.kills - log_pre.kills) - pre.team_kills[0] - pre.team_kills[1];
        return;
    }
    for (int s = 0; s < AREF_NUM_SHIPS; s++) {
        const ArefShip& a = pre.ships[s];
        const ArefShip& b = post.ships[s];
        if (b.render_shot_ticks == 6 && a.health_old > 0.0f) cov[COV_SHOT]++;
        if (a.health_old <= 0.0f) cov[COV_DEAD_SHIP_STEP]++;
        bool edge = b.x == 0.0f || b.y == 0.0f || b.x == (float)width || b.y == (float)height;
        if (a.health_old > 0.0f && edge && b.speed == 0.0f && b.vx == 0.0f && b.vy == 0.0f && b.health < a.health) {
            cov[COV_WALL_HIT]++;
        }
    }
    for (int t = 0; t < kTeams; t++) {
        if (post.score[t] > pre.score[t]) cov[COV_DAMAGE]++;
        cov[COV_KILL] += post.team_kills[t] - pre.team_kills[t];
    }
}

inline std::string coverage_json(const long* cov) {
    std::string s = "{";
    for (int c = 0; c < COV_N; c++) {
        s += std::string(c ? "," : "") + "\"" + COV_NAMES[c] + "\":" + std::to_string(cov[c]);
    }
    return s + "}";
}

// ---- Tallies ----------------------------------------------------------------------------------------------------

struct GroupCount {
    std::string group;
    long values = 0;      // differing values
    int64_t max_ulp = -1;
};

struct Tally {
    long transitions = 0, exact = 0;
    long state = 0, log = 0, obs = 0, obs_only = 0, reward = 0, terminal = 0;
    long obs_values = 0;
    std::vector<GroupCount> groups;

    void add(const GameDiff& d) {
        transitions++;
        if (!d.any()) {
            exact++;
            return;
        }
        state += d.state;
        log += d.log;
        obs += d.obs;
        reward += d.reward;
        terminal += d.terminal;
        if (d.obs && !d.state && !d.log && !d.reward && !d.terminal) obs_only++;
        for (const Mismatch& m : d.items) {
            if (m.kind == "obs") obs_values++;
            auto it = std::find_if(groups.begin(), groups.end(), [&](const GroupCount& g) { return g.group == m.group; });
            if (it == groups.end()) {
                groups.push_back({m.group});
                it = groups.end() - 1;
            }
            it->values++;
            if (m.ulp > it->max_ulp) it->max_ulp = m.ulp;
        }
    }

    std::string json() const {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "{\"transitions\":%ld,\"exact\":%ld,\"state_mismatch\":%ld,\"log_mismatch\":%ld,\"obs_mismatch\":%ld,"
            "\"obs_only_mismatch\":%ld,\"obs_values_differing\":%ld,\"reward_mismatch\":%ld,\"terminal_mismatch\":%ld,"
            "\"groups\":{",
            transitions, exact, state, log, obs, obs_only, obs_values, reward, terminal);
        std::string s = buf;
        for (size_t i = 0; i < groups.size(); i++) {
            std::snprintf(buf, sizeof(buf), "%s\"%s\":{\"values\":%ld,\"max_ulp\":%" PRId64 "}", i ? "," : "",
                          groups[i].group.c_str(), groups[i].values, groups[i].max_ulp);
            s += buf;
        }
        return s + "}}";
    }
};

// The first divergence a run found, with every value that differed in that transition.
struct FirstDivergence {
    bool found = false;
    int step = -1, game = -1;
    std::vector<Mismatch> items;

    void note(int at_step, int at_game, const std::vector<Mismatch>& its) {
        if (found || its.empty()) return;
        found = true;
        step = at_step;
        game = at_game;
        items = its;
    }

    std::string json(size_t limit = 40) const {
        if (!found) return "null";
        std::string s = "{\"step\":" + std::to_string(step) + ",\"game\":" + std::to_string(game) +
                        ",\"first\":" + mismatch_json(items.front()) + ",\"values_differing\":" +
                        std::to_string(items.size()) + ",\"values\":[";
        for (size_t i = 0; i < items.size() && i < limit; i++) s += (i ? "," : "") + mismatch_json(items[i]);
        return s + "]}";
    }
};

// One JSON line per mismatching transition, up to a limit.
struct MismatchLog {
    FILE* f = nullptr;
    int written = 0;
    int limit = 200;
    void open(const std::string& path) {
        if (!path.empty()) {
            f = std::fopen(path.c_str(), "w");
            if (!f) die("cannot write the mismatch log");
        }
    }
    void write(const char* where, int step, int game, const std::vector<Mismatch>& items, const ArefState* pre) {
        if (!f || written >= limit || items.empty()) return;
        written++;
        std::fprintf(f, "{\"where\":\"%s\",\"step\":%d,\"game\":%d", where, step, game);
        if (pre) {
            std::fprintf(f, ",\"pre\":{\"tick\":%d,\"max_ticks\":%d,\"curr_level\":%d,\"team_kills\":[%d,%d]}",
                         pre->tick, pre->max_ticks, pre->curr_level, pre->team_kills[0], pre->team_kills[1]);
        }
        std::fprintf(f, ",\"values\":[");
        for (size_t i = 0; i < items.size() && i < 64; i++) {
            std::fprintf(f, "%s%s", i ? "," : "", mismatch_json(items[i]).c_str());
        }
        std::fprintf(f, "]}\n");
    }
    ~MismatchLog() {
        if (f) std::fclose(f);
    }
};

}  // namespace admp
