// Native evaluation (--mode native; BENCHMARK_PLAN.md, amendment 5). A policy plays every env twice in lockstep: in
// the reference env, exactly as the evaluator (eval/breakout_eval.c) plays it, and in the backend's own env, the Metal
// port on the Mac's GPU or breakout.cu on an NVIDIA GPU. Each side runs the policy through the evaluator's CPU code
// (eval/eval_policy.h), in an instance of its own, and draws actions with the evaluator's sampler, random draws and
// held-out launch coin flips (eval/eval_protocol.h). So an env's two episodes are identical until the arithmetic of
// the two envs first differs, and the difference in score is what the env's own arithmetic does to the policy.
//
// Each env plays one episode on each side, as in the final-score protocol. A native episode's score is its reward
// sum: the only rewards are brick points, and the frames that a step runs after a terminal (the next episode's
// launch) cannot reach a brick. The reference side checks this against the score upstream logged, every episode.
// parity_core.hpp includes this file at its end; it uses that file's definitions.
#pragma once

#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "eval_policy.h"
#include "eval_protocol.h"
#include "parity_core.hpp"

namespace parity {

constexpr int NATIVE_EXIT_NONFINITE = 3;  // as breakout_eval: a policy with a non-finite logit has no score

inline void check_native_options(const Opts& o) {
    if (o.eval_policy.empty()) die("native mode needs --eval-policy (uniform, puffer:<checkpoint> or mpw:<file>)");
    if (o.trig_sub) die("native mode plays the reference as the evaluator does, so it takes no --trig-sub");
    if (o.ref_ftz) die("native mode plays the reference as the evaluator does, so it takes no --ref-ftz");
    if (o.max_steps <= 0 || o.popt.puffer_hidden <= 0 || o.popt.puffer_layers <= 0) {
        die("--max-steps, --puffer-hidden and --puffer-layers must be positive");
    }
}

inline std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += (char)c;
        } else if (c < 0x20) {
            char esc[8];
            std::snprintf(esc, sizeof(esc), "\\u%04x", c);
            out += esc;
        } else {
            out += (char)c;
        }
    }
    return out + "\"";
}

// One copy of the envs as the policy plays them: a policy instance of its own and each env's episode so far.
struct NativeSide {
    const char* name;
    int n;
    EvalPolicy* pol;
    std::vector<float> obs, logits;
    std::vector<uint8_t> first, active;
    std::vector<uint64_t> env_step;
    std::vector<double> score;
    std::vector<int> steps, truncated;
    int n_active;

    NativeSide(const char* side, const Opts& o)
        : name(side), n(o.envs), pol(nullptr), obs((size_t)o.envs * EVAL_OBS), logits((size_t)o.envs * EVAL_ACTIONS),
          first((size_t)o.envs, 1), active((size_t)o.envs, 1), env_step((size_t)o.envs, 0),
          score((size_t)o.envs, 0.0), steps((size_t)o.envs, 0), truncated((size_t)o.envs, 0), n_active(o.envs) {
        char err[1024] = "";
        pol = eval_policy_open(o.eval_policy.c_str(), o.envs, &o.popt, err, sizeof(err));
        if (!pol) die(err);
    }
    ~NativeSide() { eval_policy_close(pol); }
    NativeSide(const NativeSide&) = delete;
    NativeSide& operator=(const NativeSide&) = delete;

    // Actions for the observations in obs: sampled with the evaluator's draws for envs still playing, 0 for envs
    // whose episode is over. Like the evaluator, it gives no score if a playing env gets a non-finite logit.
    void act(const Opts& o, std::vector<int32_t>& out) {
        eval_policy_forward(pol, obs.data(), first.data(), logits.data());
        for (int i = 0; i < n; i++) {
            if (active[i] && !eval_logits_finite(&logits[(size_t)i * EVAL_ACTIONS])) unscorable(o, i);
        }
        for (int i = 0; i < n; i++) {
            out[i] = active[i] ? eval_sample_action(&logits[(size_t)i * EVAL_ACTIONS],
                                                    eval_unit_draw(o.seed, (uint64_t)i, env_step[i]))
                               : 0;
            env_step[i] += active[i];
        }
    }

    // A step of env i while it plays: its episode ends at a terminal, or is truncated at the step cap.
    void record(int i, float reward, bool terminal, int max_steps) {
        steps[i]++;
        score[i] += reward;
        if (terminal || steps[i] >= max_steps) {
            truncated[i] = !terminal;
            active[i] = 0;
            n_active--;
        }
    }

    [[noreturn]] void unscorable(const Opts& o, int i) const {
        std::printf("{\"tool\":\"breakout_parity\",\"mode\":\"native\",\"policy_kind\":\"%s\",\"eval_policy\":%s,"
                    "\"error\":\"nonfinite_logits\",\"side\":\"%s\",\"env\":%d,\"env_step\":%" PRIu64
                    ",\"seed\":%" PRIu64 "}\n",
                    eval_policy_kind(pol), json_string(o.eval_policy).c_str(), name, i, env_step[i], o.seed);
        std::fprintf(stderr, "breakout_parity: the policy gave a non-finite logit (%s side, env %d, step %" PRIu64
                     "): it has no score\n", name, i, env_step[i]);
        std::exit(NATIVE_EXIT_NONFINITE);
    }

    // The evaluator's summary fields: sample SD, 0 for a single episode.
    std::string summary() const {
        double sum = 0.0, ss = 0.0, step_sum = 0.0;
        long cut = 0;
        for (int i = 0; i < n; i++) sum += score[i], step_sum += steps[i], cut += truncated[i];
        const double mean = sum / n;
        for (int i = 0; i < n; i++) ss += (score[i] - mean) * (score[i] - mean);
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"episodes\":%d,\"score_mean\":%.9g,\"score_sd\":%.9g,\"truncated\":%ld,\"steps_mean\":%.9g}",
                      n, mean, n > 1 ? std::sqrt(ss / (n - 1)) : 0.0, cut, step_sum / n);
        return buf;
    }
};

// The evaluator's start: held-out launch coin flips (each env's xorshift32 state from the eval seed), then a reset,
// which keeps them. The backend's envs get the reference's states. No ball has launched yet, so the observations
// cannot depend on the coin flips, and the backend's must equal the reference's.
template <typename M>
void native_start(const Opts& o, M& m) {
    for (int i = 0; i < m.n; i++) {
        BrefState s;
        bref_get_state(i, &s);
        s.rng = eval_env_rng(o.seed, (uint64_t)i);
        bref_set_state(i, &s);
    }
    bref_reset_all();
    for (int i = 0; i < m.n; i++) {
        BrefState s;
        bref_get_state(i, &s);
        m.fresh_state(i, s);
    }
    m.commit_states();
    for (int i = 0; i < m.n; i++) {
        BrefState s;
        bref_get_state(i, &s);
        Diff d = compare(s, 0.0f, 0.0f, bref_obs_bits() + (size_t)i * BREF_OBS_SIZE, m, i, m.obs_fp16());
        if (d.discrete || d.float_fields || d.obs_values > d.obs_fp16_storage) {
            die("native mode: the two sides do not start from the same state");
        }
    }
}

// Checks a reference episode's bookkeeping against upstream's log after env i's step: an episode ends exactly when
// upstream logs one, with the reward sum as its score; a truncated episode's reward sum is its score so far.
inline void native_check_reference(const NativeSide& ref, int i, bool terminal, BrefLog& prev) {
    BrefLog lg;
    bref_get_log(i, &lg);
    const bool logged = lg.n > prev.n;
    if (logged != terminal) die("native mode: the reference's terminal and upstream's log disagree");
    if (logged) {
        if ((double)lg.score - (double)prev.score != ref.score[i]) {
            die("native mode: a reference episode's reward sum differs from the score upstream logged");
        }
        prev = lg;
    } else if (ref.truncated[i]) {
        BrefState s;
        bref_get_state(i, &s);
        if ((double)s.score != ref.score[i]) die("native mode: a truncated episode's reward sum is not its score");
    }
}

inline void native_write_csv(const std::string& path, const NativeSide& ref, const NativeSide& nat,
                             const std::vector<long>& diverged_at) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) die("cannot write the episodes csv");
    std::fprintf(f, "env,reference_score,reference_steps,reference_truncated,native_score,native_steps,"
                    "native_truncated,diverged_at\n");
    for (int i = 0; i < ref.n; i++) {
        std::fprintf(f, "%d,%.9g,%d,%d,%.9g,%d,%d,%ld\n", i, ref.score[i], ref.steps[i], ref.truncated[i],
                     nat.score[i], nat.steps[i], nat.truncated[i], diverged_at[i]);
    }
    if (std::fclose(f) != 0) die("cannot finish writing the episodes csv");
}

// Each env's native minus reference score: mean and sample SD, and how many envs never diverged.
inline std::string native_paired(const NativeSide& ref, const NativeSide& nat, const std::vector<long>& diverged_at) {
    const int n = ref.n;
    double sum = 0.0, ss = 0.0;
    long same = 0;
    for (int i = 0; i < n; i++) sum += nat.score[i] - ref.score[i], same += diverged_at[i] < 0;
    const double mean = sum / n;
    for (int i = 0; i < n; i++) {
        const double d = nat.score[i] - ref.score[i] - mean;
        ss += d * d;
    }
    char buf[192];
    std::snprintf(buf, sizeof(buf), "{\"envs\":%d,\"never_diverged\":%ld,\"mean_diff\":%.17g,\"sd_diff\":%.17g}", n,
                  same, mean, n > 1 ? std::sqrt(ss / (n - 1)) : 0.0);
    return buf;
}

template <typename M>
std::string run_native(const Opts& o, M& m) {
    native_start(o, m);
    const int n = m.n;
    std::vector<BrefLog> prev((size_t)n);
    for (int i = 0; i < n; i++) bref_get_log(i, &prev[i]);
    NativeSide ref("reference", o), nat("native", o);
    std::vector<int32_t> act_ref((size_t)n), act_nat((size_t)n);
    std::vector<float> act_f((size_t)n);
    std::vector<uint8_t> both((size_t)n);
    std::vector<long> diverged_at((size_t)n, -1);  // the step after which an env's two copies first differ
    const bool fp16 = m.obs_fp16();
    long t = 0;
    while (ref.n_active > 0 || nat.n_active > 0) {
        const uint16_t* bits = bref_obs_bits();
        for (size_t k = 0; k < ref.obs.size(); k++) ref.obs[k] = bf16_value(bits[k]);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < EVAL_OBS; k++) nat.obs[(size_t)i * EVAL_OBS + (size_t)k] = m.obs_value(i, k);
        }
        ref.act(o, act_ref);
        nat.act(o, act_nat);
        if (o.native_self_test && t == 0) act_nat[0] = (act_nat[0] + 1) % EVAL_ACTIONS;  // a deliberate difference
        for (int i = 0; i < n; i++) {
            act_f[i] = (float)act_ref[i];
            both[i] = ref.active[i] && nat.active[i];
        }
        bref_step_all(act_f.data());
        m.step(act_nat);
        t++;
        const float* rew = bref_rewards();
        const float* term = bref_terminals();
        for (int i = 0; i < n; i++) {
            if (!both[i] || diverged_at[i] >= 0) continue;
            BrefState s;
            bref_get_state(i, &s);
            Diff d = compare(s, rew[i], term[i], bref_obs_bits() + (size_t)i * BREF_OBS_SIZE, m, i, fp16);
            if (d.discrete || d.float_fields) diverged_at[i] = t;
        }
        for (int i = 0; i < n; i++) {
            const bool ref_end = term[i] > 0.5f, nat_end = m.terminal(i) > 0.5f;
            if (ref.active[i]) {
                ref.record(i, rew[i], ref_end, o.max_steps);
                native_check_reference(ref, i, ref_end, prev[i]);
            }
            if (nat.active[i]) nat.record(i, m.reward(i), nat_end, o.max_steps);
            ref.first[i] = ref_end;
            nat.first[i] = nat_end;
        }
    }
    if (!o.episodes_csv.empty()) native_write_csv(o.episodes_csv, ref, nat, diverged_at);
    char head[160];
    std::snprintf(head, sizeof(head), ",\"policy_kind\":\"%s\",\"max_steps\":%d,\"self_test\":%s,\"steps_run\":%ld",
                  eval_policy_kind(ref.pol), o.max_steps, o.native_self_test ? "true" : "false", t);
    return "{\"eval_policy\":" + json_string(o.eval_policy) + head + ",\"reference\":" + ref.summary() +
           ",\"native\":" + nat.summary() + ",\"paired\":" + native_paired(ref, nat, diverged_at) + "}";
}

}  // namespace parity
