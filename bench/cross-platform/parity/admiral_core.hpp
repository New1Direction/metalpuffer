// Backend-independent part of the Admiral parity harness: options, the comparison of one game's transition,
// tallies, coverage, the three modes and the report. A backend supplies the implementation under test: the Metal
// port (admiral_parity.mm), the same port compiled for the CPU (admiral_metal_cpu.cpp, a test backend), or
// PufferLib's own CUDA env (../cuda/admiral_parity_cuda.cu). Every mode compares against the portable reference,
// admiral.cu compiled for the CPU under the host CUDA emulation (reference/admiral_ref.*).
//
// Modes:
//   lockstep  both implementations step every game with the same actions. Each transition is compared: the
//             game's state, its cumulative log, both teams' observations, rewards and terminals, and the shared
//             curriculum. Then the implementation's states, logs and curriculum are overwritten with the
//             reference's, so the next transition starts from identical inputs.
//   free      both run on their own from their own initial states, each choosing actions from its own states.
//             Records the step at which each game first diverges, when the curriculum first diverges, and every
//             finished episode.
//   speed     env-only throughput, with a replay check (run_speed).
//
// Matched and natural runs. --math-sub reruns each reference step with the implementation's own results for every
// sinf, cosf, hypotf, asinf, sqrtf, fmodf and remainderf call the step makes (M::eval_math computes them on the
// device). --ref-ftz runs the reference with subnormals flushed to zero, as Apple GPUs flush them. A natural run
// uses neither.
//
// The curriculum is admiral.cu's d_curriculum, one for all games. Lockstep re-syncs it every step. In a free run
// it couples the games once their outcomes differ. While the mastered level stays put, which random and sticky
// play never move, a difference reaches only its bookkeeping (wins, level_wins, total_games), which no game reads.
// Once the mastered level moves (purposeful play moves it), it changes the level every game plays next, so
// free-running statistics are like-for-like only while it is fixed. The report says whether and when it moved.
//
// C++17, so that nvcc and clang++ both compile it.
#pragma once

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "admiral_episodes.hpp"

#ifndef REF_MODE
#define REF_MODE "unknown"
#endif

namespace admp {

constexpr int kMathPasses = 8;  // a substituted value can move later arguments in the same step: rerun until none do

struct Opts {
    std::string mode = "lockstep";
    int agents = 4096;
    int steps = 256;
    uint64_t seed = 1;
    int policy = AREF_POLICY_RANDOM;
    bool math_sub = false;
    bool ref_ftz = false;
    int repeats = 5;               // speed mode: timed blocks after one untimed warm-up block
    bool speed_self_test = false;  // speed mode: corrupt the timed path on purpose; the replay check must fail
    bool self_test = false;        // lockstep and free: corrupt the implementation once; the comparison must see it
    std::string scenario = "none";  // lockstep and free: "edges" starts every ship at a wall (apply_edges_scenario)
    int mastered_level = -1;        // lockstep and free: the shared curriculum's start (apply_mastered_level); -1 keeps it
    std::string port = "examples/puffer_admiral.metal";
    std::string ini_dir = "bench/cross-platform/reference/pufferlib/config";
    std::string json_out;
    std::string mismatch_log;
    std::string episodes_csv;
};

inline Opts parse(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die(("missing value for " + a).c_str());
            return argv[++i];
        };
        if (a == "--mode") o.mode = next();
        else if (a == "--agents") o.agents = std::atoi(next().c_str());
        else if (a == "--steps") o.steps = std::atoi(next().c_str());
        else if (a == "--seed") o.seed = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--policy") {
            std::string p = next();
            o.policy = -1;
            for (int k = 0; k < AREF_POLICY_KINDS; k++) {
                if (p == AREF_POLICY_NAMES[k]) o.policy = k;
            }
            if (o.policy < 0) die("--policy must be random, sticky or purposeful");
        }
        else if (a == "--math-sub") o.math_sub = true;
        else if (a == "--ref-ftz") o.ref_ftz = true;
        else if (a == "--repeats") o.repeats = std::atoi(next().c_str());
        else if (a == "--speed-self-test") o.speed_self_test = true;
        else if (a == "--self-test") o.self_test = true;
        else if (a == "--scenario") o.scenario = next();
        else if (a == "--mastered-level") o.mastered_level = std::atoi(next().c_str());
        else if (a == "--port") o.port = next();
        else if (a == "--ini-dir") o.ini_dir = next();
        else if (a == "--json") o.json_out = next();
        else if (a == "--mismatch-log") o.mismatch_log = next();
        else if (a == "--episodes-csv") o.episodes_csv = next();
        else die(("unknown option " + a).c_str());
    }
    if (o.mode != "lockstep" && o.mode != "free" && o.mode != "speed") die("--mode must be lockstep, free or speed");
    if (o.scenario != "none" && o.scenario != "edges") die("--scenario must be none or edges");
    if (o.agents < kTeams || o.agents % kTeams != 0) die("--agents must be a positive multiple of 2 (two per game)");
    if (o.steps < 0) die("--steps must not be negative");
    if (o.mastered_level < -1) die("--mastered-level must not be negative");
    if (o.mode == "speed") {
        if (o.steps <= 0 || o.repeats <= 0) die("speed mode needs positive --steps and --repeats");
        if (o.math_sub || o.ref_ftz || o.self_test || o.scenario != "none" || o.mastered_level >= 0) {
            die("speed mode does not use the reference");
        }
        o.policy = AREF_POLICY_RANDOM;  // the plan's env-only protocol: random actions
    }
    return o;
}

// ---- The reference step ----------------------------------------------------------------------------------------

// The host libm's value of a call: what the reference computes when nothing is substituted (admiral_ref.cpp).
inline float host_math(const ArefMathCall& c) {
    switch (c.fn) {
        case AREF_MATH_SIN: return ::sinf(c.x);
        case AREF_MATH_COS: return ::cosf(c.x);
        case AREF_MATH_HYPOT: return ::hypotf(c.x, c.y);
        case AREF_MATH_ASIN: return ::asinf(c.x);
        case AREF_MATH_SQRT: return ::sqrtf(c.x);
        case AREF_MATH_FMOD: return ::fmodf(c.x, c.y);
        case AREF_MATH_REMAINDER: return ::remainderf(c.x, c.y);
        default: die("unknown math function");
    }
}

// How often the device's value of each function differs from the host libm's, over the distinct calls of each step.
struct MathDiff {
    long calls = 0, differ = 0;
    int64_t max_ulp = 0;

    void add(float host, float device) {
        calls++;
        if (float_bits(host) == float_bits(device) || (std::isnan(host) && std::isnan(device))) return;
        differ++;
        max_ulp = std::max(max_ulp, ulp_distance(host, device));
    }
};

struct MathStats {
    long steps = 0;
    long calls = 0;         // distinct calls given the device's value, summed over steps
    long passes = 0;        // reference runs, summed over steps
    int max_passes = 0;
    long final_misses = 0;  // calls without a device value in the last allowed pass (0 when matching is complete)
    MathDiff by_fn[AREF_MATH_KINDS];

    std::string json() const {
        static const char* const names[AREF_MATH_KINDS] = {"sinf", "cosf", "hypotf", "asinf", "sqrtf", "fmodf",
                                                           "remainderf"};
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"steps\":%ld,\"device_values\":%ld,\"reference_passes\":%ld,\"max_passes_in_a_step\":%d,"
                      "\"override_misses\":%ld,\"device_vs_host\":{",
                      steps, calls, passes, max_passes, final_misses);
        std::string s = buf;
        for (int f = 0; f < AREF_MATH_KINDS; f++) {
            std::snprintf(buf, sizeof(buf), "%s\"%s\":{\"calls\":%ld,\"differ\":%ld,\"max_ulp\":%" PRId64 "}",
                          f ? "," : "", names[f], by_fn[f].calls, by_fn[f].differ, by_fn[f].max_ulp);
            s += buf;
        }
        return s + "}}";
    }
};

// One reference call (a step or the reset), optionally with subnormals flushed to zero (its inputs keep theirs).
template <typename F>
void ref_run_raw(const Opts& o, F&& once) {
    std::fenv_t saved;
    if (o.ref_ftz) {
        std::fegetenv(&saved);
#ifdef FE_DFL_DISABLE_DENORMS_ENV
        if (std::fesetenv(FE_DFL_DISABLE_DENORMS_ENV) != 0) die("cannot enable flush-to-zero");
#else
        die("--ref-ftz needs FE_DFL_DISABLE_DENORMS_ENV (macOS); CUDA keeps subnormals unless built with -ftz=true");
#endif
    }
    once();
    if (o.ref_ftz) std::fesetenv(&saved);
}

// With --math-sub: rerun the call from the same states, logs and curriculum until every math call it makes has the
// device's value (a substituted sine can move a ship, which changes later arguments in the same step).
template <typename M, typename F>
void ref_run(const Opts& o, M& m, F&& once, MathStats& ms) {
    if (!o.math_sub) {
        ref_run_raw(o, once);
        return;
    }
    const int games = aref_num_games();
    std::vector<ArefState> st((size_t)games);
    std::vector<ArefLog> lg((size_t)games);
    ArefCurriculum cur;
    for (int g = 0; g < games; g++) {
        aref_get_state(g, &st[(size_t)g]);
        aref_get_log(g, &lg[(size_t)g]);
    }
    aref_get_curriculum(&cur);
    std::vector<ArefMathCall> calls;
    std::vector<float> values;
    int pass = 0;
    for (;; pass++) {
        if (pass > 0) {
            for (int g = 0; g < games; g++) {
                aref_set_state(g, &st[(size_t)g]);
                aref_set_log(g, &lg[(size_t)g]);
            }
            aref_set_curriculum(&cur);
        }
        if (aref_math_override((int)calls.size(), calls.data(), values.data()) != 0) die("math override rejected");
        const long misses_before = aref_math_misses();
        aref_math_record(1);
        ref_run_raw(o, once);
        aref_math_record(0);
        const long misses = aref_math_misses() - misses_before;
        if (pass > 0 && misses == 0) break;
        if (pass == kMathPasses - 1) {
            ms.final_misses += misses;
            break;
        }
        const ArefMathCall* rec = nullptr;
        const int k = aref_math_recorded(&rec);
        std::vector<ArefMathCall> fresh(rec, rec + k);
        std::vector<float> got;
        m.eval_math(fresh, got);
        if (got.size() != fresh.size()) die("eval_math returned the wrong number of values");
        for (size_t i = 0; i < fresh.size(); i++) ms.by_fn[fresh[i].fn].add(host_math(fresh[i]), got[i]);
        calls.insert(calls.end(), fresh.begin(), fresh.end());
        values.insert(values.end(), got.begin(), got.end());
    }
    aref_math_override(0, nullptr, nullptr);
    ms.steps++;
    ms.calls += (long)calls.size();
    ms.passes += pass + 1;
    ms.max_passes = std::max(ms.max_passes, pass + 1);
}

template <typename M>
void ref_step(const Opts& o, M& m, const float* actions, MathStats& ms) {
    ref_run(o, m, [actions] {
        if (aref_step(actions) != 0) die("the reference rejected the actions");
    }, ms);
}

// ---- Shared set-up ---------------------------------------------------------------------------------------------

// Both created from the same config and reset. The reference's reset (puf_reset: every game spawns and observes)
// takes the device's math values too in a matched run.
template <typename M>
MathStats init_both(const Opts& o, M& m) {
    const std::string def = o.ini_dir + "/default.ini", adm = o.ini_dir + "/admiral.ini";
    if (aref_create(o.agents, def.c_str(), adm.c_str()) != 0) die("reference creation failed");
    ArefDeviceConfig cfg;
    aref_get_device_config(&cfg);
    m.init(o, cfg);
    MathStats ms;
    ref_run(o, m, [] { aref_reset(); }, ms);
    m.reset();
    return ms;
}

inline void policy_actions(const Opts& o, int step, int games, const ArefState* states, size_t state_stride,
                           float* actions, float* prev) {
    for (int g = 0; g < games; g++) {
        const ArefState* s = reinterpret_cast<const ArefState*>(reinterpret_cast<const char*>(states) +
                                                                (size_t)g * state_stride);
        for (int t = 0; t < kTeams; t++) {
            const size_t at = ((size_t)g * kTeams + (size_t)t) * kAtns;
            aref_policy_team(o.policy, o.seed, g, t, step, s, actions + at, prev + at);
        }
    }
}

// --scenario edges, after both resets: every ship starts 2 units inside one edge of the arena, heading out at top
// speed (admiral.h MS), so its first move crosses the edge and meets admiral.cu's wall rule (gpu_step: clamped to the
// arena, stopped, 0.25 damage). Ships spawn near the centre of a 2000-unit arena and move under 3 units a step, so
// natural play in a short run rarely reaches that rule (the coverage counts show how often). The same state goes to
// both implementations; the comparison of the reset that precedes it is unaffected.
template <typename M>
void apply_edges_scenario(M& m) {
    ArefConfig cfg;
    aref_get_config(&cfg);
    for (int g = 0; g < m.games; g++) {
        ArefState s;
        aref_get_state(g, &s);
        for (int i = 0; i < AREF_NUM_SHIPS; i++) {
            ArefShip& ship = s.ships[i];
            switch ((g + i) % 4) {
                case 0: ship.x = 2.0f; ship.heading = 3.14159265f; break;
                case 1: ship.x = (float)cfg.width - 2.0f; ship.heading = 0.0f; break;
                case 2: ship.y = 2.0f; ship.heading = 4.71238898f; break;
                default: ship.y = (float)cfg.height - 2.0f; ship.heading = 1.57079633f; break;
            }
            ship.speed = 5.66f;
            ship.rudder = 0.0f;
        }
        if (aref_set_state(g, &s) != 0) die("the reference rejected the scenario's state");
        std::memcpy(&m.st(g), &s, kStateBytes);
    }
    m.commit();
}

// Starts the shared curriculum (d_curriculum) at a mastered level on both sides, after the resets. Play rarely gets
// near the last level, where upstream's GPU env assigns levels differently from its CPU env: admiral.cu:666-673
// against admiral.h:453-458, and gpu_curriculum_level_for_env against curriculum_level_for_env.
template <typename M>
void apply_mastered_level(M& m, int level) {
    ArefConfig cfg;
    aref_get_config(&cfg);
    if (level > cfg.num_levels) die("--mastered-level is above the number of levels");
    ArefCurriculum c;
    aref_get_curriculum(&c);
    c.mastered_level = level;
    aref_set_curriculum(&c);
    m.curriculum() = c;
    m.commit();
}

template <typename M>
void self_test_corrupt(M& m) {
    // One ulp on game 0's first ship, after the implementation's step and before the comparison.
    float& x = m.st(0).ships[0].x;
    x = bits_float(float_bits(x) ^ 1u);
}

// Every game and the curriculum, after both resets and before any step. Keeps each game's comparison in per_game
// when given.
template <typename M>
std::string check_initial(M& m, FirstDivergence& first, MismatchLog& log, std::vector<GameDiff>* per_game = nullptr) {
    Tally t;
    for (int g = 0; g < m.games; g++) {
        GameDiff d = compare_game(g, m);
        t.add(d);
        first.note(-1, g, d.items);
        log.write("initial", -1, g, d.items, nullptr);
        if (per_game) per_game->push_back(d);
    }
    std::vector<Mismatch> c = compare_curriculum(m);
    first.note(-1, -1, c);
    return "{\"games\":" + t.json() + ",\"curriculum_identical\":" + (c.empty() ? "true" : "false") + "}";
}

// ---- Lockstep ---------------------------------------------------------------------------------------------------

template <typename M>
std::string run_lockstep(const Opts& o, M& m, MismatchLog& log) {
    const int games = m.games;
    const size_t agents = (size_t)games * kTeams;
    FirstDivergence first;
    const std::string initial = check_initial(m, first, log);
    if (o.scenario == "edges") apply_edges_scenario(m);
    if (o.mastered_level >= 0) apply_mastered_level(m, o.mastered_level);
    Tally t;
    long cov[COV_N] = {0};
    long curriculum_steps_differing = 0;
    std::vector<float> act(agents * kAtns), prev(agents * kAtns, 0.0f);
    std::vector<ArefState> pre((size_t)games);
    std::vector<ArefLog> log_pre((size_t)games);
    ArefCurriculum cur_start, cur_pre;
    aref_get_curriculum(&cur_start);
    ArefConfig cfg;
    aref_get_config(&cfg);
    MathStats ms;
    long subnormal_pre = 0, subnormal_post = 0;
    for (int step = 0; step < o.steps; step++) {
        for (int g = 0; g < games; g++) {
            aref_get_state(g, &pre[(size_t)g]);
            aref_get_log(g, &log_pre[(size_t)g]);
        }
        aref_get_curriculum(&cur_pre);
        policy_actions(o, step, games, pre.data(), sizeof(ArefState), act.data(), prev.data());
        ref_step(o, m, act.data(), ms);
        m.step(act);
        if (o.self_test && step == 0) self_test_corrupt(m);
        for (int g = 0; g < games; g++) {
            ArefState post;
            ArefLog log_post;
            aref_get_state(g, &post);
            aref_get_log(g, &log_post);
            count_coverage(pre[(size_t)g], post, log_pre[(size_t)g], log_post, aref_terminals()[(size_t)g * kTeams],
                           cfg.width, cfg.height, cov);
            subnormal_pre += state_has_subnormal(pre[(size_t)g]);
            subnormal_post += state_has_subnormal(post) ||
                              has_subnormal(aref_obs() + (size_t)g * kTeams * kObs, (size_t)kTeams * kObs) ||
                              has_subnormal(aref_rewards() + (size_t)g * kTeams, kTeams);
            GameDiff d = compare_game(g, m);
            t.add(d);
            first.note(step, g, d.items);
            log.write("lockstep", step, g, d.items, &pre[(size_t)g]);
            std::memcpy(&m.st(g), &post, kStateBytes);  // re-sync: the next transition starts from the reference
            m.log(g) = log_post;
        }
        ArefCurriculum cur_post;
        aref_get_curriculum(&cur_post);
        if (cur_post.mastered_level > cur_pre.mastered_level) cov[COV_MASTERED_LEVEL_UP]++;
        std::vector<Mismatch> c = compare_curriculum(m);
        if (!c.empty()) {
            curriculum_steps_differing++;
            first.note(step, -1, c);
            log.write("lockstep_curriculum", step, -1, c, nullptr);
        }
        m.curriculum() = cur_post;
        m.commit();
    }
    ArefCurriculum cur_end;
    aref_get_curriculum(&cur_end);
    char extra[512];
    std::snprintf(extra, sizeof(extra),
                  ",\"curriculum_steps_differing\":%ld,\"mastered_level_start\":%d,\"mastered_level_end\":%d,"
                  "\"mastered_level_moved\":%s,\"subnormals\":{\"pre_state\":%ld,\"post_state_obs_or_reward\":%ld},"
                  "\"math\":",
                  curriculum_steps_differing, cur_start.mastered_level, cur_end.mastered_level,
                  cur_end.mastered_level != cur_start.mastered_level ? "true" : "false", subnormal_pre, subnormal_post);
    return "{\"initial\":" + initial + ",\"steps\":" + t.json() + ",\"coverage\":" + coverage_json(cov) +
           ",\"first_divergence\":" + first.json() + extra + ms.json() + "}";
}

// ---- Free running ----------------------------------------------------------------------------------------------

// Compares game g after a free-running step and notes where it first differed. A game is compared until its
// trajectory differs: after that, its values describe a different game, not the port.
template <typename M>
void note_free_game(int step, int g, M& m, const ArefState* pre, FirstPerGame& any, FirstPerGame& traj,
                    FirstDivergence& first_any, FirstDivergence& first_traj, MismatchLog& log) {
    if (traj.seen(g)) return;
    GameDiff d = compare_game(g, m);
    if (!d.any()) return;
    const bool new_any = !any.seen(g), new_traj = trajectory_differs(d);
    any.note(g, step, d.items);
    first_any.note(step, g, d.items);
    if (new_traj) {
        const std::vector<Mismatch> items = trajectory_items(d);
        traj.note(g, step, items);
        first_traj.note(step, g, items);
    }
    if (new_any || new_traj) log.write(new_traj ? "free_trajectory" : "free", step, g, d.items, pre);
}

// The shared curriculum in a free run: when the two first differ, and whether the mastered level moved, after which
// free-running statistics are no longer like-for-like (see the top of this file).
struct CurriculumWatch {
    int first_div = kNever, mastered_first_div = kNever, moved_ref = kNever, moved_impl = kNever;
    int start_ref = 0, start_impl = 0, end_ref = 0, end_impl = 0;

    template <typename M>
    void begin(M& m) {
        ArefCurriculum ref;
        aref_get_curriculum(&ref);
        start_ref = end_ref = ref.mastered_level;
        start_impl = end_impl = m.curriculum().mastered_level;
    }

    template <typename M>
    void after_step(int step, M& m, FirstDivergence& first, MismatchLog& log) {
        ArefCurriculum ref;
        aref_get_curriculum(&ref);
        end_ref = ref.mastered_level;
        end_impl = m.curriculum().mastered_level;
        if (first_div == kNever) {
            const std::vector<Mismatch> c = compare_curriculum(m);
            if (!c.empty()) {
                first_div = step;
                first.note(step, -1, c);
                log.write("free_curriculum", step, -1, c, nullptr);
            }
        }
#ifndef ADMP_MUTANT_NO_DIVERGENCE_CHECK
        if (mastered_first_div == kNever && end_ref != end_impl) mastered_first_div = step;
#endif
        if (moved_ref == kNever && end_ref != start_ref) moved_ref = step;
        if (moved_impl == kNever && end_impl != start_impl) moved_impl = step;
    }

    std::string json() const {
        const bool fixed = moved_ref == kNever && moved_impl == kNever;
        return "{\"first_divergence_step\":" + step_or_null(first_div) + ",\"mastered_level_first_divergence_step\":" +
               step_or_null(mastered_first_div) + ",\"mastered_level_start_reference\":" + std::to_string(start_ref) +
               ",\"mastered_level_start_impl\":" + std::to_string(start_impl) + ",\"mastered_level_end_reference\":" +
               std::to_string(end_ref) + ",\"mastered_level_end_impl\":" + std::to_string(end_impl) +
               ",\"mastered_level_first_move_step_reference\":" + step_or_null(moved_ref) +
               ",\"mastered_level_first_move_step_impl\":" + step_or_null(moved_impl) +
               ",\"fixed_curriculum\":" + (fixed ? "true" : "false") + "}";
    }
};

template <typename M>
void read_logs(M& m, std::vector<ArefLog>& ref, std::vector<ArefLog>& impl) {
    for (int g = 0; g < m.games; g++) {
        aref_get_log(g, &ref[(size_t)g]);
        impl[(size_t)g] = m.log(g);
    }
}

inline void write_episodes_csv(const std::string& path, const EpisodeTrack& ref, const EpisodeTrack& impl,
                               const char* impl_kind) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) die("cannot write the episodes csv");
    std::fputs(kEpisodesCsvHeader, f);
    ref.write_csv(f, "reference");
    impl.write_csv(f, impl_kind);
    std::fclose(f);
}

template <typename M>
std::string run_free(const Opts& o, M& m, MismatchLog& log) {
    const int games = m.games;
    const size_t slice = (size_t)games * kTeams * kAtns;
    FirstDivergence first_any, first_traj;
    FirstPerGame any(games), traj(games);
    std::vector<GameDiff> at_reset;
    const std::string initial = check_initial(m, first_any, log, &at_reset);
    if (o.scenario == "edges") apply_edges_scenario(m);
    if (o.mastered_level >= 0) apply_mastered_level(m, o.mastered_level);
    for (int g = 0; g < games; g++) {
        any.note(g, -1, at_reset[(size_t)g].items);
        const std::vector<Mismatch> items = trajectory_items(at_reset[(size_t)g]);
        traj.note(g, -1, items);
        first_traj.note(-1, g, items);
    }
    std::vector<float> act_ref(slice), act_impl(slice), prev_ref(slice, 0.0f), prev_impl(slice, 0.0f);
    std::vector<ArefState> st_ref((size_t)games), st_impl((size_t)games);
    std::vector<ArefLog> logs_ref((size_t)games), logs_impl((size_t)games);
    read_logs(m, logs_ref, logs_impl);
    EpisodeTrack ep_ref, ep_impl;
    ep_ref.begin(games, logs_ref);
    ep_impl.begin(games, logs_impl);
    CurriculumWatch cw;
    cw.begin(m);
    MathStats ms;
    for (int step = 0; step < o.steps; step++) {
        for (int g = 0; g < games; g++) {
            aref_get_state(g, &st_ref[(size_t)g]);
            st_impl[(size_t)g] = m.st(g);
        }
        policy_actions(o, step, games, st_ref.data(), sizeof(ArefState), act_ref.data(), prev_ref.data());
        policy_actions(o, step, games, st_impl.data(), sizeof(ArefState), act_impl.data(), prev_impl.data());
        ref_step(o, m, act_ref.data(), ms);
        m.step(act_impl);
        if (o.self_test && step == 0) self_test_corrupt(m);
        for (int g = 0; g < games; g++) {
            note_free_game(step, g, m, &st_ref[(size_t)g], any, traj, first_any, first_traj, log);
        }
        read_logs(m, logs_ref, logs_impl);
        ep_ref.step(step, games, logs_ref, aref_rewards(), aref_terminals());
        ep_impl.step(step, games, logs_impl, m.rewards(), m.terminals());
        cw.after_step(step, m, first_any, log);
    }
    if (!o.episodes_csv.empty()) write_episodes_csv(o.episodes_csv, ep_ref, ep_impl, m.kind());
    return "{\"initial\":" + initial + ",\"any_value\":" + any.json() + ",\"trajectory\":" + traj.json() +
           ",\"curriculum\":" + cw.json() + ",\"reference_episodes\":" + ep_ref.summary_json() +
           ",\"impl_episodes\":" + ep_impl.summary_json() + ",\"first_divergence\":" + first_any.json() +
           ",\"first_trajectory_divergence\":" + first_traj.json() + ",\"math\":" + ms.json() + "}";
}

// ---- Speed --------------------------------------------------------------------------------------------------------

// Env-only throughput (BENCHMARK_PLAN.md section 8): random actions, no policy, no reference. The backend runs a
// block of --steps env steps back to back in one submission (Metal: one command buffer; CUDA: one CUDA graph), so
// neither side pays a host round trip per step, then waits for the device. One untimed warm-up block runs first,
// then --repeats timed blocks. Every block uses the same --steps action slices, drawn by the random policy.
//
// Afterwards the whole sequence is replayed one step at a time, from the same starting state, through the step path
// the parity modes check against the reference. The final envs, curriculum, observations, rewards and terminals
// must be bit-identical, so a timed path that skipped a step or reused an action slice cannot report a rate.
// --speed-self-test gives the timed path the first action slice for every step, to show the check catches it.
template <typename M>
std::string run_speed(const Opts& o, M& m, bool* replay_identical) {
    const int steps = o.steps, games = m.games;
    const size_t agents = (size_t)games * kTeams, slice = agents * kAtns;
    std::vector<float> pool(slice * (size_t)steps), prev(slice, 0.0f);
    std::vector<ArefState> unused((size_t)games);
    for (int k = 0; k < steps; k++) {
        policy_actions(o, k, games, unused.data(), sizeof(ArefState), pool.data() + (size_t)k * slice, prev.data());
    }
    std::vector<float> timed_pool = pool;
    if (o.speed_self_test) {
        for (int k = 1; k < steps; k++) std::copy(pool.begin(), pool.begin() + (long)slice, timed_pool.begin() + (long)k * (long)slice);
    }
    const std::vector<uint8_t> start = m.save_state();
    m.speed_prepare(timed_pool, steps);
    m.speed_block();  // warm-up
    std::vector<double> seconds;
    for (int r = 0; r < o.repeats; r++) {
        const auto t0 = std::chrono::steady_clock::now();
        m.speed_block();
        seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    const std::vector<uint8_t> timed_end = m.save_state();

    m.load_state(start);
    const long replayed = (long)(o.repeats + 1) * steps;
    std::vector<float> a(slice);
    for (long t = 0; t < replayed; t++) {
        const long k = t % steps;
        std::copy(pool.begin() + k * (long)slice, pool.begin() + (k + 1) * (long)slice, a.begin());
        m.step(a);
    }
    *replay_identical = (m.save_state() == timed_end);

    std::vector<double> rates;
    for (double sec : seconds) rates.push_back((double)agents * steps / sec);
    std::vector<double> sorted = rates;
    std::sort(sorted.begin(), sorted.end());
    const size_t mid = sorted.size() / 2;
    const double median = sorted.size() % 2 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
    auto list = [](const std::vector<double>& v, const char* fmt) {
        std::string s = "[";
        char b[64];
        for (size_t i = 0; i < v.size(); i++) {
            std::snprintf(b, sizeof(b), fmt, v[i]);
            s += (i ? "," : "") + std::string(b);
        }
        return s + "]";
    };
    char head[640];
    std::snprintf(head, sizeof(head),
                  "{\"submission\":\"%s\",\"steps_per_block\":%d,\"warmup_blocks\":1,\"repeats\":%d,"
                  "\"agent_steps_per_block\":%ld,\"median_agent_steps_per_s\":%.17g,\"median_game_steps_per_s\":%.17g,"
                  "\"replayed_steps\":%ld,\"replay_identical\":%s,\"self_test\":%s,",
                  m.speed_submission(), steps, o.repeats, (long)agents * steps, median, median / kTeams, replayed,
                  *replay_identical ? "true" : "false", o.speed_self_test ? "true" : "false");
    return std::string(head) + "\"block_seconds\":" + list(seconds, "%.17g") +
           ",\"agent_steps_per_s\":" + list(rates, "%.17g") + "}";
}

// Runs the selected mode against backend M and prints the JSON report. M provides:
//   int games; const char* kind(); std::string device_name();
//   void init(const Opts&, const ArefDeviceConfig&)   create the envs and the curriculum (puf_vec_create)
//   void reset()                                       puf_reset
//   void step(const std::vector<float>& actions)       puf_step; actions [game][team][15]
//   ArefState& st(int game); ArefLog& log(int game); ArefCurriculum& curriculum()
//                                    host views, read after reset and step, written before commit
//   void commit()                    make host-side writes visible to the device
//   const float* obs(); const float* rewards(); const float* terminals()   [game][team][...]
//   void eval_math(const std::vector<ArefMathCall>&, std::vector<float>&)  the device's value of each call
// and, for speed mode:
//   const char* speed_submission()
//   void speed_prepare(const std::vector<float>& actions, int steps)   steps slices of [game][team][15]
//   void speed_block()                 run the steps back to back in one submission and wait for the device
//   std::vector<uint8_t> save_state(); void load_state(const std::vector<uint8_t>&)
//                                      the envs, curriculum, observations, rewards and terminals
template <typename M>
int parity_main(M& m, int argc, char** argv) {
    Opts o = parse(argc, argv);
    const MathStats reset_math = init_both(o, m);
    MismatchLog log;
    log.open(o.mismatch_log);
    std::string body;
    bool replay_identical = true;
    if (o.mode == "lockstep") body = run_lockstep(o, m, log);
    else if (o.mode == "free") body = run_free(o, m, log);
    else body = run_speed(o, m, &replay_identical);
    char head[1024];
    std::snprintf(head, sizeof(head),
                  "{\"tool\":\"admiral_parity\",\"backend\":\"%s\",\"mode\":\"%s\",\"reference_build\":\"%s\","
                  "\"device\":%s,\"policy\":\"%s\",\"agents\":%d,\"games\":%d,\"steps\":%d,\"seed\":%" PRIu64 ","
                  "\"reference_ftz\":%s,\"math_substituted\":%s,\"self_test\":%s,\"scenario\":\"%s\","
                  "\"reset_math\":%s,\"result\":",
                  m.kind(), o.mode.c_str(), REF_MODE, json_str(m.device_name()).c_str(), AREF_POLICY_NAMES[o.policy],
                  o.agents, m.games, o.steps, o.seed, o.ref_ftz ? "true" : "false", o.math_sub ? "true" : "false",
                  o.self_test ? "true" : "false", o.scenario.c_str(), reset_math.json().c_str());
    std::string out = std::string(head) + body + "}\n";
    if (!o.json_out.empty()) {
        FILE* f = std::fopen(o.json_out.c_str(), "w");
        if (!f) die("cannot write the json report");
        std::fputs(out.c_str(), f);
        std::fclose(f);
    }
    std::fputs(out.c_str(), stdout);
    aref_destroy();
    return replay_identical ? 0 : 1;
}

}  // namespace admp
