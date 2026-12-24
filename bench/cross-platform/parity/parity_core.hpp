// Backend-independent part of the Breakout parity harness: options, the comparison of one transition, tallies,
// event coverage and the three modes. A backend (the Metal plugin in breakout_parity.mm, PufferLib's own CUDA env
// in ../cuda/breakout_parity_cuda.cu) supplies the implementation under test; see parity_main below for what it
// must provide. Every mode compares against the portable reference (PufferLib's breakout.cu compiled for the CPU).
//
// Modes:
//   lockstep  both implementations step every env; each transition is compared, then the implementation's state
//             is overwritten with the reference state so the next transition again starts from identical inputs
//   free      both run on their own from the same start and the same action streams; records the first step at
//             which each env diverges, every finished episode and per-env totals
//   edge      single transitions (a few steps) from adversarial states: brick corners, walls, paddle edges,
//             balls lost in each frame of the skip, last bricks of a board, random states
//   speed     env-only throughput of the implementation under test, with a replay check
//   native    a policy plays every env in both, one episode each, as the evaluator plays it (native_eval.hpp)
//
// C++17, so that nvcc and clang++ both compile it.
#pragma once

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "parity_common.h"
}
#include "eval_protocol.h"

#ifndef REF_MODE
#define REF_MODE "unknown"
#endif

namespace parity {

struct Opts {
    std::string mode = "lockstep";
    int envs = 4096;
    int steps = 1024;
    uint64_t seed = 1;
    int policy = PAR_POLICY_MIXED;
    bool fp32_obs = false;
    int edge_cases = 8192;  // per kind
    int edge_steps = 3;
    int repeats = 5;               // speed mode: timed blocks after one untimed warm-up block
    bool speed_self_test = false;  // speed mode: corrupt the timed path on purpose, so the replay check must fail
    bool trig_sub = false;  // rerun each reference step with the device's sin/cos values
    bool ref_ftz = false;   // run the reference with subnormals flushed to zero (Apple GPUs flush them)
    std::string plugin = "examples/puffer_breakout.metal";
    std::string ini_dir = "bench/cross-platform/reference/pufferlib/config";
    std::string shader_dir = "shaders";
    std::string json_out;
    std::string episodes_csv;
    std::string env_csv;  // free mode: per-env totals over the run, one row per env
    std::string mismatch_log;
    // native mode: the policy, as breakout_eval's --policy, and the evaluator's step cap and PufferLib policy shape
    std::string eval_policy;
    int max_steps = EVAL_DEFAULT_MAX_STEPS;
    EvalPolicyOptions popt = {EVAL_PUFFER_DEFAULT_HIDDEN, EVAL_PUFFER_DEFAULT_LAYERS};
    bool native_self_test = false;  // change the native side's first action of env 0 on purpose: env 0 must diverge
};

inline const char* const POLICY_NAMES[] = {"random", "sticky", "tracker", "mixed"};

[[noreturn]] inline void die(const char* msg) {
    std::fprintf(stderr, "breakout_parity: %s\n", msg);
    std::exit(2);
}

inline void check_native_options(const Opts& o);  // native_eval.hpp

inline Opts parse(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die(("missing value for " + a).c_str());
            return argv[++i];
        };
        if (a == "--mode") o.mode = next();
        else if (a == "--envs") o.envs = std::atoi(next().c_str());
        else if (a == "--steps") o.steps = std::atoi(next().c_str());
        else if (a == "--seed") o.seed = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--policy") {
            std::string p = next();
            o.policy = -1;
            for (int k = 0; k < 4; k++) if (p == POLICY_NAMES[k]) o.policy = k;
            if (o.policy < 0) die("--policy must be random, sticky, tracker or mixed");
        }
        else if (a == "--obs") {
            std::string v = next();
            if (v != "fp16" && v != "fp32") die("--obs must be fp16 or fp32");
            o.fp32_obs = (v == "fp32");
        }
        else if (a == "--edge-cases") o.edge_cases = std::atoi(next().c_str());
        else if (a == "--edge-steps") o.edge_steps = std::atoi(next().c_str());
        else if (a == "--repeats") o.repeats = std::atoi(next().c_str());
        else if (a == "--speed-self-test") o.speed_self_test = true;
        else if (a == "--plugin") o.plugin = next();
        else if (a == "--ini-dir") o.ini_dir = next();
        else if (a == "--shader-dir") o.shader_dir = next();
        else if (a == "--json") o.json_out = next();
        else if (a == "--episodes-csv") o.episodes_csv = next();
        else if (a == "--env-csv") o.env_csv = next();
        else if (a == "--mismatch-log") o.mismatch_log = next();
        else if (a == "--trig-sub") o.trig_sub = true;
        else if (a == "--ref-ftz") o.ref_ftz = true;
        else if (a == "--eval-policy") o.eval_policy = next();
        else if (a == "--max-steps") o.max_steps = std::atoi(next().c_str());
        else if (a == "--puffer-hidden") o.popt.puffer_hidden = std::atoi(next().c_str());
        else if (a == "--puffer-layers") o.popt.puffer_layers = std::atoi(next().c_str());
        else if (a == "--native-self-test") o.native_self_test = true;
        else die(("unknown option " + a).c_str());
    }
    if (o.mode != "lockstep" && o.mode != "free" && o.mode != "edge" && o.mode != "speed" && o.mode != "native") {
        die("--mode must be lockstep, free, edge, speed or native");
    }
    if (o.mode == "native") check_native_options(o);
    if (o.envs <= 0 || o.steps < 0 || o.edge_cases < 0 || o.edge_steps <= 0) die("sizes must be positive");
    if (o.mode == "speed") {
        if (o.steps <= 0 || o.repeats <= 0) die("speed mode needs positive --steps and --repeats");
        o.policy = PAR_POLICY_RANDOM;  // the plan's env-only protocol: random actions
    }
    return o;
}

inline float bf16_value(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint32_t float_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline bool has_subnormal(const BrefState& s) {
    for (int f = 0; f < PAR_NUM_FIELDS; f++) {
        if (!PAR_FIELDS[f].is_float) continue;
        float v = par_field_float(&s, f);
        if (v != 0.0f && std::fpclassify(v) == FP_SUBNORMAL) return true;
    }
    return false;
}

// Reference step with optional trig substitution: rerun from the same states until every sin/cos argument the
// step uses has the device's value (a changed value in frame 1 can change the angles of frames 2-3).
inline long g_final_trig_misses = 0;  // sin/cos calls without a device value in the last pass of a substituted step

// The reference's steps only, optionally with subnormals flushed to zero (the inputs keep theirs).
inline void ref_step_raw(const Opts& o, const std::vector<float>& act_f) {
    std::fenv_t saved;
    if (o.ref_ftz) {
        std::fegetenv(&saved);
#ifdef FE_DFL_DISABLE_DENORMS_ENV
        if (std::fesetenv(FE_DFL_DISABLE_DENORMS_ENV) != 0) die("cannot enable flush-to-zero");
#else
        die("--ref-ftz needs FE_DFL_DISABLE_DENORMS_ENV (macOS); CUDA keeps subnormals unless built with -ftz=true");
#endif
    }
    bref_step_all(act_f.data());
    if (o.ref_ftz) std::fesetenv(&saved);
}

template <typename M>
void ref_step(const Opts& o, M& m, const std::vector<BrefState>& pre, const std::vector<float>& act_f, long* args_out) {
    if (!o.trig_sub) {
        ref_step_raw(o, act_f);
        return;
    }
    std::vector<float> args_all, sv_all, cv_all;
    std::vector<BrefLog> logs(m.n);  // a rerun must not add an episode to the log twice
    for (int e = 0; e < m.n; e++) bref_get_log(e, &logs[e]);
    for (int pass = 0; pass < 6; pass++) {
        for (int e = 0; e < m.n; e++) {
            bref_set_state(e, &pre[e]);
            bref_set_log(e, &logs[e]);
        }
        bref_trig_override((int)args_all.size(), args_all.data(), sv_all.data(), cv_all.data());
        long misses_before = bref_trig_override_misses();
        bref_trig_record(1);
        ref_step_raw(o, act_f);
        bref_trig_record(0);
        long misses = bref_trig_override_misses() - misses_before;
        if (pass > 0 && misses == 0) break;
        if (pass == 5) g_final_trig_misses += misses;
        const float* args = nullptr;
        int k = bref_trig_recorded(&args);
        std::vector<float> fresh(args, args + k), sv, cv;
        m.eval_trig(fresh.data(), k, sv, cv);
        args_all.insert(args_all.end(), fresh.begin(), fresh.end());
        sv_all.insert(sv_all.end(), sv.begin(), sv.end());
        cv_all.insert(cv_all.end(), cv.begin(), cv.end());
    }
    bref_trig_override(0, nullptr, nullptr, nullptr);
    if (args_out) *args_out += (long)args_all.size();
}

// What one compared transition showed.
struct Diff {
    bool discrete = false;        // an integer field, the brick mask, the reward or the terminal flag differs
    bool float_fields = false;    // a float field differs (and nothing discrete)
    uint32_t float_mask = 0;      // which float fields differ
    int64_t max_ulp[8] = {0};
    int obs_values = 0;           // observations that differ with the state identical
    int obs_fp16_storage = 0;     // of those, values below fp16's normal range (|x| < 2^-14) in fp16 mode
    int first_field = -1;         // first differing field, -2 reward, -3 terminal
};

template <typename M>
Diff compare(const BrefState& ref, float ref_rew, float ref_term, const uint16_t* ref_obs, M& m, int env,
             bool fp16) {
    Diff d;
    const BrefState& ms = m.st(env);
    for (int f = 0; f < PAR_NUM_FIELDS; f++) {
        uint32_t a = par_field_bits(&ref, f);
        uint32_t b = par_field_bits(&ms, f);
        if (a == b) continue;
        if (d.first_field < 0) d.first_field = f;
        if (PAR_FIELDS[f].is_float) {
            d.float_fields = true;
            d.float_mask |= 1u << f;
            int64_t u = par_ulp_distance(par_field_float(&ref, f), par_field_float(&ms, f));
            if (u > d.max_ulp[f]) d.max_ulp[f] = u;
        } else {
            d.discrete = true;
        }
    }
    if (float_bits(ref_rew) != float_bits(m.reward(env))) {
        d.discrete = true;
        if (d.first_field < 0) d.first_field = -2;
    }
    if (float_bits(ref_term) != float_bits(m.terminal(env))) {
        d.discrete = true;
        if (d.first_field < 0) d.first_field = -3;
    }
    if (d.discrete) d.float_fields = false;
    if (!d.discrete && !d.float_fields) {
        for (int k = 0; k < BREF_OBS_SIZE; k++) {
            float want = bf16_value(ref_obs[k]);
            float got = m.obs_value(env, k);
            if (float_bits(want) == float_bits(got)) continue;
            d.obs_values++;
            if (fp16 && std::fabs(want) < 6.103515625e-05f) d.obs_fp16_storage++;
        }
    }
    return d;
}

inline std::string field_name(int f) {
    if (f == -2) return "reward";
    if (f == -3) return "terminal";
    return f >= 0 ? PAR_FIELDS[f].name : "none";
}

inline std::string state_json(const BrefState& s) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "{\"paddle_x\":%.9g,\"paddle_y\":%.9g,\"ball_x\":%.9g,\"ball_y\":%.9g,\"ball_vx\":%.9g,\"ball_vy\":%.9g,"
        "\"paddle_width\":%.9g,\"ball_speed\":%.9g,\"score\":%d,\"balls_fired\":%d,\"hits\":%d,\"num_balls\":%d,"
        "\"tick\":%d,\"rng\":%u,\"brick_mask\":[%u,%u,%u,%u]}",
        s.paddle_x, s.paddle_y, s.ball_x, s.ball_y, s.ball_vx, s.ball_vy, s.paddle_width, s.ball_speed, s.score,
        s.balls_fired, s.hits, s.num_balls, s.tick, s.rng, s.brick_mask[0], s.brick_mask[1], s.brick_mask[2],
        s.brick_mask[3]);
    return buf;
}

// Event flags of a reference transition, to explain mismatches.
enum { EV_LAUNCH = 1, EV_PADDLE = 2, EV_BRICK = 4, EV_LOST = 8, EV_TERMINAL = 16 };

inline int events(const BrefState& pre, const BrefState& post, float term) {
    int e = 0;
    if (pre.balls_fired == 0) e |= EV_LAUNCH;
    if (post.hits > pre.hits) e |= EV_PADDLE;
    if (post.score != pre.score) e |= EV_BRICK;
    if (post.num_balls < pre.num_balls) e |= EV_LOST | EV_LAUNCH;
    if (term != 0.0f) e |= EV_TERMINAL | EV_LAUNCH;
    return e;
}

// Situations a transition exercised, counted over every compared transition (not only mismatches), so a report
// can show which rules the comparison actually reached.
enum {
    COV_LAUNCH, COV_PADDLE, COV_BRICK, COV_MULTI_BRICK, COV_LOST, COV_TERMINAL, COV_RESET_MID_FRAMESKIP,
    COV_BOARD_REFILL, COV_PADDLE_SHRINK, COV_SPEED_UP, COV_MAX_SCORE, COV_N
};
inline const char* const COV_NAMES[COV_N] = {"launch", "paddle_hit", "brick_hit", "multi_brick_step", "ball_lost", "terminal",
                                "reset_mid_frameskip", "board_refill", "paddle_shrink", "speed_up", "max_score"};

inline uint32_t coverage(const BrefState& pre, const BrefState& post, float rew, float term) {
    uint32_t c = 0;
    bool pre_any = pre.brick_mask[0] | pre.brick_mask[1] | pre.brick_mask[2] | pre.brick_mask[3];
    bool post_any = post.brick_mask[0] | post.brick_mask[1] | post.brick_mask[2] | post.brick_mask[3];
    int ev = events(pre, post, term);
    if (ev & EV_LAUNCH) c |= 1u << COV_LAUNCH;
    if (ev & EV_PADDLE) c |= 1u << COV_PADDLE;
    if (rew > 0.0f) c |= 1u << COV_BRICK;
    if (rew > 7.0f) c |= 1u << COV_MULTI_BRICK;  // more than the largest single brick value
    if (ev & EV_LOST) c |= 1u << COV_LOST;
    if (term != 0.0f) {
        c |= 1u << COV_TERMINAL;
        if (post.tick == 1 || post.tick == 2) c |= 1u << COV_RESET_MID_FRAMESKIP;  // frames ran on the new episode
        if ((float)pre.score + rew >= 864.0f) c |= 1u << COV_MAX_SCORE;
    } else {
        if (pre_any && !post_any) c |= 1u << COV_BOARD_REFILL;
        if (post.paddle_width < pre.paddle_width) c |= 1u << COV_PADDLE_SHRINK;
        if (post.ball_speed > pre.ball_speed) c |= 1u << COV_SPEED_UP;
    }
    return c;
}

// Tallies for lockstep and edge transitions.
struct Tally {
    long transitions = 0, exact = 0, float_only = 0, discrete = 0;
    long obs_checked = 0, obs_diff_transitions = 0, obs_diff_values = 0, obs_fp16_storage = 0;
    long field_mismatch[PAR_NUM_FIELDS] = {0};
    int64_t field_max_ulp[8] = {0};
    long float_only_by_event[32] = {0};
    long float_only_no_event = 0;
    long reward_mismatch = 0, terminal_mismatch = 0;
    long subnormal_inputs = 0, subnormal_input_mismatches = 0;

    long covered[COV_N] = {0};

    template <typename M>
    void add(const Diff& d, int ev, const BrefState& ref, M& m, int env, bool subnormal_pre, uint32_t cov) {
        transitions++;
        for (int c = 0; c < COV_N; c++) {
            if (cov & (1u << c)) covered[c]++;
        }
        if (subnormal_pre) {
            subnormal_inputs++;
            if (d.discrete || d.float_fields) subnormal_input_mismatches++;
        }
        for (int f = 0; f < PAR_NUM_FIELDS; f++) {
            if (par_field_bits(&ref, f) != par_field_bits(&m.st(env), f)) field_mismatch[f]++;
        }
        for (int f = 0; f < 8; f++) {
            if (d.max_ulp[f] > field_max_ulp[f]) field_max_ulp[f] = d.max_ulp[f];
        }
        if (d.first_field == -2) reward_mismatch++;
        if (d.first_field == -3) terminal_mismatch++;
        if (d.discrete) {
            discrete++;
        } else if (d.float_fields) {
            float_only++;
            if (ev == 0) float_only_no_event++;
            float_only_by_event[ev & 31]++;
        } else {
            obs_checked++;
            if (d.obs_values) {
                obs_diff_transitions++;
                obs_diff_values += d.obs_values;
                obs_fp16_storage += d.obs_fp16_storage;
            }
            if (d.obs_values == d.obs_fp16_storage) exact++;
        }
    }

    std::string json() const {
        std::string s = "{";
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "\"transitions\":%ld,\"exact\":%ld,\"float_only\":%ld,\"discrete\":%ld,\"reward_mismatch\":%ld,"
            "\"terminal_mismatch\":%ld,\"subnormal_inputs\":%ld,\"subnormal_input_mismatches\":%ld,", transitions, exact,
            float_only, discrete, reward_mismatch, terminal_mismatch, subnormal_inputs, subnormal_input_mismatches);
        s += buf;
        std::snprintf(buf, sizeof(buf),
            "\"obs_checked_transitions\":%ld,\"obs_diff_transitions\":%ld,\"obs_diff_values\":%ld,"
            "\"obs_diff_fp16_storage\":%ld,", obs_checked, obs_diff_transitions, obs_diff_values, obs_fp16_storage);
        s += buf;
        s += "\"field_mismatch\":{";
        for (int f = 0; f < PAR_NUM_FIELDS; f++) {
            std::snprintf(buf, sizeof(buf), "%s\"%s\":%ld", f ? "," : "", PAR_FIELDS[f].name, field_mismatch[f]);
            s += buf;
        }
        s += "},\"float_field_max_ulp\":{";
        for (int f = 0; f < 8; f++) {
            std::snprintf(buf, sizeof(buf), "%s\"%s\":%" PRId64, f ? "," : "", PAR_FIELDS[f].name, field_max_ulp[f]);
            s += buf;
        }
        s += "},\"float_only_by_event\":{";
        bool first = true;
        for (int e = 0; e < 32; e++) {
            if (!float_only_by_event[e]) continue;
            std::string name;
            if (e & EV_LAUNCH) name += "launch+";
            if (e & EV_PADDLE) name += "paddle+";
            if (e & EV_BRICK) name += "brick+";
            if (e & EV_LOST) name += "lost+";
            if (e & EV_TERMINAL) name += "terminal+";
            name = name.empty() ? "none" : name.substr(0, name.size() - 1);
            std::snprintf(buf, sizeof(buf), "%s\"%s\":%ld", first ? "" : ",", name.c_str(), float_only_by_event[e]);
            s += buf;
            first = false;
        }
        s += "},\"coverage\":{";
        for (int c = 0; c < COV_N; c++) {
            std::snprintf(buf, sizeof(buf), "%s\"%s\":%ld", c ? "," : "", COV_NAMES[c], covered[c]);
            s += buf;
        }
        s += "}}";
        return s;
    }
};

struct MismatchLog {
    FILE* f = nullptr;
    int written = 0;
    int limit = 200;
    void open(const std::string& path) {
        if (!path.empty()) f = std::fopen(path.c_str(), "w");
    }
    template <typename M>
    void write(const char* where, int env, int step, int action, const BrefState& pre, const BrefState& ref,
               float ref_rew, float ref_term, M& m, const Diff& d) {
        if (!f || written >= limit) return;
        written++;
        std::fprintf(f, "{\"where\":\"%s\",\"env\":%d,\"step\":%d,\"action\":%d,\"first_field\":\"%s\",\"pre\":%s,"
                        "\"ref\":%s,\"ref_reward\":%.9g,\"ref_terminal\":%g,\"impl\":%s,\"impl_reward\":%.9g,"
                        "\"impl_terminal\":%g}\n",
            where, env, step, action, field_name(d.first_field).c_str(), state_json(pre).c_str(),
            state_json(ref).c_str(), ref_rew, ref_term, state_json(m.st(env)).c_str(), m.reward(env),
            m.terminal(env));
    }
    ~MismatchLog() {
        if (f) std::fclose(f);
    }
};

template <typename M>
void init_both(const Opts& o, M& m) {
    std::string def = o.ini_dir + "/default.ini";
    std::string brk = o.ini_dir + "/breakout.ini";
    if (bref_create(o.envs, def.c_str(), brk.c_str()) != 0) die("reference allocation failed");
    m.init(o);
    m.init_trig();
    bref_reset_all();
    m.reset();
}

// Initial states must already agree before any step.
template <typename M>
Tally check_initial(M& m, bool fp16) {
    Tally t;
    for (int e = 0; e < m.n; e++) {
        BrefState ref;
        bref_get_state(e, &ref);
        Diff d = compare(ref, 0.0f, 0.0f, bref_obs_bits() + (size_t)e * BREF_OBS_SIZE, m, e, fp16);
        t.add(d, 0, ref, m, e, has_subnormal(ref), 0);
    }
    return t;
}

template <typename M>
std::string run_lockstep(const Opts& o, M& m, MismatchLog& log) {
    const bool fp16 = m.obs_fp16();
    Tally init = check_initial(m, fp16);
    Tally t;
    std::vector<int> prev(m.n, 0);
    std::vector<int32_t> act_i(m.n);
    std::vector<float> act_f(m.n);
    std::vector<BrefState> pre(m.n);
    long trig_args = 0;
    for (int step = 0; step < o.steps; step++) {
        for (int e = 0; e < m.n; e++) {
            bref_get_state(e, &pre[e]);
            act_i[e] = par_action(o.policy, o.seed, e, step, &pre[e], &prev[e]);
            act_f[e] = (float)act_i[e];
        }
        ref_step(o, m, pre, act_f, &trig_args);
        m.step(act_i);
        for (int e = 0; e < m.n; e++) {
            BrefState ref;
            bref_get_state(e, &ref);
            float rr = bref_rewards()[e], rt = bref_terminals()[e];
            Diff d = compare(ref, rr, rt, bref_obs_bits() + (size_t)e * BREF_OBS_SIZE, m, e, fp16);
            t.add(d, events(pre[e], ref, rt), ref, m, e, has_subnormal(pre[e]), coverage(pre[e], ref, rr, rt));
            if (d.discrete || d.float_fields) log.write("lockstep", e, step, act_i[e], pre[e], ref, rr, rt, m, d);
            m.st(e) = ref;  // re-sync: the next transition starts from the reference state
        }
        m.commit_states();
    }
    char extra[160];
    std::snprintf(extra, sizeof(extra), ",\"trig_substituted\":%s,\"trig_arguments\":%ld,\"trig_override_misses\":%ld}",
                  o.trig_sub ? "true" : "false", trig_args, g_final_trig_misses);
    return "{\"initial\":" + init.json() + ",\"steps\":" + t.json() + extra;
}

// One finished episode. steps < 0 when the backend does not count agent steps.
struct Episode {
    double score, frames, steps;
};

template <typename M>
std::string run_free(const Opts& o, M& m) {
    const bool fp16 = m.obs_fp16();
    std::vector<int> prev_ref(m.n, 0), prev_impl(m.n, 0);
    std::vector<int32_t> act_m(m.n);
    std::vector<float> act_r(m.n);
    std::vector<int> first_div(m.n, -1), first_field(m.n, -1);
    std::vector<BrefLog> log_prev(m.n);
    for (int e = 0; e < m.n; e++) bref_get_log(e, &log_prev[e]);
    std::vector<Episode> ref_eps, impl_eps;
    std::vector<BrefState> pre_ref(m.n);
    long trig_args = 0;
    struct Totals { double reward = 0, terminals = 0, lives_lost = 0, paddle_hits = 0; };
    std::vector<Totals> tot_ref(m.n), tot_impl(m.n);
    for (int step = 0; step < o.steps; step++) {
        for (int e = 0; e < m.n; e++) {
            bref_get_state(e, &pre_ref[e]);
            act_r[e] = (float)par_action(o.policy, o.seed, e, step, &pre_ref[e], &prev_ref[e]);
            act_m[e] = par_action(o.policy, o.seed, e, step, &m.st(e), &prev_impl[e]);
        }
        std::vector<BrefState> pre_impl(m.n);
        for (int e = 0; e < m.n; e++) pre_impl[e] = m.st(e);
        ref_step(o, m, pre_ref, act_r, &trig_args);
        m.step(act_m);
        for (int e = 0; e < m.n; e++) {
            BrefState post_ref;
            bref_get_state(e, &post_ref);
            const BrefState& post_impl = m.st(e);
            float rt_e = bref_terminals()[e], mt_e = m.terminal(e);
            tot_ref[e].reward += bref_rewards()[e];
            tot_impl[e].reward += m.reward(e);
            tot_ref[e].terminals += rt_e != 0.0f;
            tot_impl[e].terminals += mt_e != 0.0f;
            tot_ref[e].lives_lost += (events(pre_ref[e], post_ref, rt_e) & EV_LOST) != 0;
            tot_impl[e].lives_lost += (events(pre_impl[e], post_impl, mt_e) & EV_LOST) != 0;
            tot_ref[e].paddle_hits += (events(pre_ref[e], post_ref, rt_e) & EV_PADDLE) != 0;
            tot_impl[e].paddle_hits += (events(pre_impl[e], post_impl, mt_e) & EV_PADDLE) != 0;
        }
        for (int e = 0; e < m.n; e++) {
            BrefState ref;
            bref_get_state(e, &ref);
            float rr = bref_rewards()[e], rt = bref_terminals()[e];
            if (first_div[e] < 0) {
                Diff d = compare(ref, rr, rt, bref_obs_bits() + (size_t)e * BREF_OBS_SIZE, m, e, fp16);
                if (d.discrete || d.float_fields || d.obs_values > d.obs_fp16_storage) {
                    first_div[e] = step;
                    first_field[e] = d.first_field;
                }
            }
            if (rt != 0.0f) {
                BrefLog now;
                bref_get_log(e, &now);
                ref_eps.push_back({now.score - log_prev[e].score, now.episode_length - log_prev[e].episode_length, 0});
                log_prev[e] = now;
            }
        }
        m.drain_episodes(impl_eps);
    }
    if (!o.episodes_csv.empty()) {
        FILE* f = std::fopen(o.episodes_csv.c_str(), "w");
        if (!f) die("cannot write episodes csv");
        std::fprintf(f, "impl,score,frames,steps\n");
        for (const Episode& ep : ref_eps) std::fprintf(f, "reference,%.0f,%.0f,\n", ep.score, ep.frames);
        for (const Episode& ep : impl_eps) {
            if (ep.steps < 0) std::fprintf(f, "%s,%.0f,%.0f,\n", m.kind(), ep.score, ep.frames);
            else std::fprintf(f, "%s,%.0f,%.0f,%.0f\n", m.kind(), ep.score, ep.frames, ep.steps);
        }
        std::fclose(f);
    }
    if (!o.env_csv.empty()) {
        FILE* f = std::fopen(o.env_csv.c_str(), "w");
        if (!f) die("cannot write env csv");
        std::fprintf(f, "env,first_divergence_step,ref_reward,impl_reward,ref_terminals,impl_terminals,"
                        "ref_lives_lost,impl_lives_lost,ref_paddle_steps,impl_paddle_steps\n");
        for (int e = 0; e < m.n; e++) {
            std::fprintf(f, "%d,%d,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f\n", e, first_div[e], tot_ref[e].reward,
                         tot_impl[e].reward, tot_ref[e].terminals, tot_impl[e].terminals, tot_ref[e].lives_lost,
                         tot_impl[e].lives_lost, tot_ref[e].paddle_hits, tot_impl[e].paddle_hits);
        }
        std::fclose(f);
    }
    long never = 0;
    std::vector<long> by_field(PAR_NUM_FIELDS + 3, 0);
    std::vector<int> divs;
    for (int e = 0; e < m.n; e++) {
        if (first_div[e] < 0) {
            never++;
            continue;
        }
        divs.push_back(first_div[e]);
        by_field[first_field[e] + 3]++;
    }
    std::sort(divs.begin(), divs.end());
    auto pct = [&](double q) { return divs.empty() ? -1 : divs[(size_t)(q * (divs.size() - 1))]; };
    double rs = 0, rf = 0, ms = 0, mf = 0;
    for (const Episode& ep : ref_eps) { rs += ep.score; rf += ep.frames; }
    for (const Episode& ep : impl_eps) { ms += ep.score; mf += ep.frames; }
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
        "{\"envs\":%d,\"steps\":%d,\"envs_never_diverged\":%ld,\"first_divergence_step\":{\"min\":%d,\"p10\":%d,"
        "\"median\":%d,\"p90\":%d,\"max\":%d},\"reference_episodes\":%zu,\"impl_episodes\":%zu,"
        "\"reference_mean_score\":%.17g,\"impl_mean_score\":%.17g,\"reference_mean_frames\":%.17g,"
        "\"impl_mean_frames\":%.17g,\"first_divergence_field\":{",
        m.n, o.steps, never, divs.empty() ? -1 : divs.front(), pct(0.1), pct(0.5), pct(0.9),
        divs.empty() ? -1 : divs.back(), ref_eps.size(), impl_eps.size(), ref_eps.empty() ? 0.0 : rs / ref_eps.size(),
        impl_eps.empty() ? 0.0 : ms / impl_eps.size(), ref_eps.empty() ? 0.0 : rf / ref_eps.size(),
        impl_eps.empty() ? 0.0 : mf / impl_eps.size());
    std::string s = buf;
    bool first = true;
    for (int f = -3; f < PAR_NUM_FIELDS; f++) {
        if (!by_field[f + 3]) continue;
        std::snprintf(buf, sizeof(buf), "%s\"%s\":%ld", first ? "" : ",", field_name(f).c_str(), by_field[f + 3]);
        s += buf;
        first = false;
    }
    std::snprintf(buf, sizeof(buf), "},\"trig_arguments\":%ld,\"trig_override_misses\":%ld}", trig_args,
                  g_final_trig_misses);
    return s + buf;
}

template <typename M>
std::string run_edge(const Opts& o, M& m, MismatchLog& log) {
    const bool fp16 = m.obs_fp16();
    std::string s = "{";
    std::vector<int32_t> act_i(m.n);
    std::vector<float> act_f(m.n);
    std::vector<BrefState> pre(m.n);
    for (int kind = 0; kind < PAR_EDGE_KINDS; kind++) {
        Tally t;
        for (int base = 0; base < o.edge_cases; base += m.n) {
            for (int e = 0; e < m.n; e++) {
                BrefState st;
                par_edge_state(kind, o.seed, base + e, &st);
                bref_set_state(e, &st);
                m.fresh_state(e, st);
            }
            m.commit_states();
            for (int j = 0; j < o.edge_steps; j++) {
                for (int e = 0; e < m.n; e++) {
                    bref_get_state(e, &pre[e]);
                    act_i[e] = (int)(par_key(o.seed, (uint64_t)(base + e), (uint64_t)(7000 + j)) % 3u);
                    act_f[e] = (float)act_i[e];
                }
                ref_step(o, m, pre, act_f, nullptr);
                m.step(act_i);
                for (int e = 0; e < m.n; e++) {
                    if (base + e >= o.edge_cases) continue;
                    BrefState ref;
                    bref_get_state(e, &ref);
                    float rr = bref_rewards()[e], rt = bref_terminals()[e];
                    Diff d = compare(ref, rr, rt, bref_obs_bits() + (size_t)e * BREF_OBS_SIZE, m, e, fp16);
                    t.add(d, events(pre[e], ref, rt), ref, m, e, has_subnormal(pre[e]), coverage(pre[e], ref, rr, rt));
                    if (d.discrete || d.float_fields) {
                        log.write(PAR_EDGE_NAMES[kind], base + e, j, act_i[e], pre[e], ref, rr, rt, m, d);
                    }
                    m.st(e) = ref;
                }
                m.commit_states();
            }
        }
        s += std::string(kind ? "," : "") + "\"" + PAR_EDGE_NAMES[kind] + "\":" + t.json();
    }
    char extra[96];
    std::snprintf(extra, sizeof(extra), ",\"trig_substituted\":%s,\"trig_override_misses\":%ld}",
                  o.trig_sub ? "true" : "false", g_final_trig_misses);
    return s + extra;
}



// Env-only throughput (BENCHMARK_PLAN.md section 8): random actions, no policy, no reference. The backend runs a
// block of --steps env steps back to back in one submission (Metal: one command buffer; CUDA: one CUDA graph), so
// neither side pays a host round trip per step, then waits for the device. One untimed warm-up block runs first,
// then --repeats timed blocks. Every block uses the same --steps action slices, each from par_key as the random
// policy draws them.
//
// Afterwards the whole sequence is replayed one step at a time, from the same starting state, through the step path
// that the parity modes check against the reference. The final states, observations, rewards and terminals must be
// bit-identical, so a timed path that skipped a step or reused an action slice cannot report a rate.
// --speed-self-test gives the timed path the first action slice for every step, to show the check catches it.
template <typename M>
std::string run_speed(const Opts& o, M& m, bool* replay_identical) {
    const int steps = o.steps;
    const size_t n = (size_t)m.n;
    std::vector<int32_t> pool(n * (size_t)steps);
    for (int k = 0; k < steps; k++) {
        for (size_t e = 0; e < n; e++) pool[(size_t)k * n + e] = (int32_t)(par_key(o.seed, e, (uint64_t)k) % 3u);
    }
    std::vector<int32_t> timed_pool = pool;
    if (o.speed_self_test) {
        for (int k = 1; k < steps; k++) std::copy(pool.begin(), pool.begin() + (long)n, timed_pool.begin() + (long)(k * n));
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
    std::vector<int32_t> a(n);
    for (long t = 0; t < replayed; t++) {
        const long k = t % steps;
        std::copy(pool.begin() + k * (long)n, pool.begin() + (k + 1) * (long)n, a.begin());
        m.step(a);
    }
    *replay_identical = (m.save_state() == timed_end);

    std::vector<double> rates;
    for (double sec : seconds) rates.push_back((double)n * steps / sec);
    std::vector<double> sorted = rates;
    std::sort(sorted.begin(), sorted.end());
    const size_t mid = sorted.size() / 2;
    const double median = sorted.size() % 2 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
    auto list = [](const std::vector<double>& v, const char* fmt) {
        std::string s = "[";
        char buf[64];
        for (size_t i = 0; i < v.size(); i++) {
            std::snprintf(buf, sizeof(buf), fmt, v[i]);
            s += (i ? "," : "") + std::string(buf);
        }
        return s + "]";
    };
    char head[512];
    std::snprintf(head, sizeof(head),
        "{\"submission\":\"%s\",\"steps_per_block\":%d,\"warmup_blocks\":1,\"repeats\":%d,"
        "\"transitions_per_block\":%ld,\"median_transitions_per_s\":%.17g,\"median_frames_per_s\":%.17g,"
        "\"replayed_steps\":%ld,\"replay_identical\":%s,\"self_test\":%s,",
        m.speed_submission(), steps, o.repeats, (long)n * steps, median, 3.0 * median, replayed,
        *replay_identical ? "true" : "false", o.speed_self_test ? "true" : "false");
    return std::string(head) + "\"block_seconds\":" + list(seconds, "%.17g") +
           ",\"transitions_per_s\":" + list(rates, "%.17g") + "}";
}

// Runs the selected mode against backend M and prints the JSON report. M provides:
//   int n; const char* kind(); std::string device_name(); bool obs_fp16(); const char* obs_name();
//   void init(const Opts&); void init_trig(); void reset(); void step(const std::vector<int32_t>&);
//   BrefState& st(int env)             host view of an env's state (read after step, write before commit)
//   void fresh_state(int env, const BrefState&)   a new state with its episode counters cleared
//   void commit_states()               make host-side state writes visible to the device
//   float reward(int), terminal(int), obs_value(int env, int k);
//   void eval_trig(const float* args, int k, std::vector<float>& sin, std::vector<float>& cos);
//   void drain_episodes(std::vector<Episode>&)    episodes finished since the last call
// and, for speed mode:
//   const char* speed_submission()     how a block is submitted
//   void speed_prepare(const std::vector<int32_t>& actions, int steps)   steps slices of n actions
//   void speed_block()                 run the steps back to back in one submission and wait for the device
//   std::vector<uint8_t> save_state(); void load_state(const std::vector<uint8_t>&)
//                                      every env's state, observations, rewards and terminals
template <typename M>
std::string run_native(const Opts& o, M& m);  // native_eval.hpp, included at the end of this file

template <typename M>
int parity_main(M& m, int argc, char** argv) {
    Opts o = parse(argc, argv);
    init_both(o, m);
    MismatchLog log;
    log.open(o.mismatch_log);
    std::string body;
    bool replay_identical = true;
    if (o.mode == "lockstep") body = run_lockstep(o, m, log);
    else if (o.mode == "free") body = run_free(o, m);
    else if (o.mode == "speed") body = run_speed(o, m, &replay_identical);
    else if (o.mode == "native") body = run_native(o, m);
    else body = run_edge(o, m, log);
    char head[1024];
    std::snprintf(head, sizeof(head),
        "{\"tool\":\"breakout_parity\",\"backend\":\"%s\",\"mode\":\"%s\",\"reference_build\":\"%s\","
        "\"device\":\"%s\",\"obs\":\"%s\",\"policy\":\"%s\",\"envs\":%d,\"steps\":%d,\"seed\":%" PRIu64 ","
        "\"edge_cases_per_kind\":%d,\"edge_steps\":%d,\"reference_ftz\":%s,\"trig_substituted\":%s,\"result\":",
        m.kind(), o.mode.c_str(), REF_MODE, m.device_name().c_str(), m.obs_name(),
        o.mode == "native" ? "eval_policy" : POLICY_NAMES[o.policy], o.envs,
        o.steps, o.seed, o.edge_cases, o.edge_steps, o.ref_ftz ? "true" : "false", o.trig_sub ? "true" : "false");
    std::string out = std::string(head) + body + "}\n";
    if (!o.json_out.empty()) {
        FILE* f = std::fopen(o.json_out.c_str(), "w");
        if (!f) die("cannot write json");
        std::fputs(out.c_str(), f);
        std::fclose(f);
    }
    std::fputs(out.c_str(), stdout);
    bref_destroy();
    return replay_identical ? 0 : 1;
}

}  // namespace parity

#include "native_eval.hpp"
