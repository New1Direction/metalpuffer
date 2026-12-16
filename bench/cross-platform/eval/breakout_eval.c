// Independent evaluator for Breakout policies from either engine.
//
// Environment: the portable reference, PufferLib's breakout.cu compiled verbatim (see reference/). Policies run
// through their own engine's CPU inference code (eval_policy.h). Everything else is the same for every policy:
//   - each env's launch coin flips are seeded from the eval seed, not the training seeds (held-out starts)
//   - actions are sampled from softmax(logits) by inverse CDF with a counter-based generator keyed by
//     (eval seed, env, env step), so a given policy and seed always produce the same episodes
//   - fixed mode (default): every env plays exactly --episodes-per-env episodes, then stops, so short episodes
//     are not over-represented; --stop-after K instead mirrors PufferLib's eval loop (all envs run until K episodes
//     have completed in total, and every completed episode counts)
//   - an episode reaching --max-steps agent steps is truncated: its score so far is recorded and flagged, and
//     that env stops
//   - episode score and frames come from upstream's own per-env Log accumulators (score, episode_length)
//   - a policy that gives a non-finite logit for any decision it takes (a diverged network: NaN or infinite
//     weights) has no softmax and so no score: the evaluator stops there, prints where it happened as JSON and
//     exits with EXIT_NONFINITE
#include "breakout_ref.h"
#include "eval_policy.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DEFAULT_ENVS 1024
#define DEFAULT_MAX_STEPS 36000  // 108,000 frames at frameskip 3
#define PUFFER_DEFAULT_HIDDEN 32
#define PUFFER_DEFAULT_LAYERS 4
#define EXIT_NONFINITE 3

typedef struct {
    const char* policy;
    const char* ini_dir;
    const char* episodes_csv;
    int envs, episodes_per_env, max_steps;
    long stop_after;
    uint64_t seed;
    EvalPolicyOptions popt;
} Options;

typedef struct {
    int env, index, steps, truncated;
    double score, frames;
} Episode;

static void usage(void) {
    fprintf(stderr,
            "usage: breakout_eval --self-test\n"
            "       breakout_eval --policy uniform|puffer:<checkpoint>|mpw:<file.mpw> [--envs N]\n"
            "         [--episodes-per-env E | --stop-after K] [--seed S] [--max-steps M]\n"
            "         [--puffer-hidden H] [--puffer-layers L] [--ini-dir DIR] [--episodes-csv PATH]\n");
    exit(2);
}

static long parse_long(const char* flag, const char* v, long lo, long hi) {
    char* end = NULL;
    const long x = strtol(v, &end, 10);
    if (end == v || *end != '\0' || x < lo || x > hi) {
        fprintf(stderr, "%s: expected an integer in [%ld, %ld], got '%s'\n", flag, lo, hi, v);
        exit(2);
    }
    return x;
}

static int self_test(void);

static Options parse(int argc, char** argv) {
    if (argc == 2 && !strcmp(argv[1], "--self-test")) exit(self_test());
    Options o = {.policy = NULL, .ini_dir = "bench/cross-platform/reference/pufferlib/config", .episodes_csv = NULL,
                 .envs = DEFAULT_ENVS, .episodes_per_env = 1, .max_steps = DEFAULT_MAX_STEPS, .stop_after = 0,
                 .seed = 1, .popt = {PUFFER_DEFAULT_HIDDEN, PUFFER_DEFAULT_LAYERS}};
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (i + 1 >= argc) usage();
        const char* v = argv[++i];
        if (!strcmp(a, "--policy")) o.policy = v;
        else if (!strcmp(a, "--envs")) o.envs = (int)parse_long(a, v, 1, 1 << 20);
        else if (!strcmp(a, "--episodes-per-env")) o.episodes_per_env = (int)parse_long(a, v, 1, 1 << 20);
        else if (!strcmp(a, "--stop-after")) o.stop_after = parse_long(a, v, 1, 1L << 40);
        else if (!strcmp(a, "--seed")) o.seed = (uint64_t)parse_long(a, v, 0, 1L << 62);
        else if (!strcmp(a, "--max-steps")) o.max_steps = (int)parse_long(a, v, 1, 1 << 30);
        else if (!strcmp(a, "--puffer-hidden")) o.popt.puffer_hidden = (int)parse_long(a, v, 1, 4096);
        else if (!strcmp(a, "--puffer-layers")) o.popt.puffer_layers = (int)parse_long(a, v, 1, 64);
        else if (!strcmp(a, "--ini-dir")) o.ini_dir = v;
        else if (!strcmp(a, "--episodes-csv")) o.episodes_csv = v;
        else usage();
    }
    if (!o.policy) usage();
    return o;
}

static uint64_t mix64(uint64_t z) {  // splitmix64 finalizer
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double unit_draw(uint64_t seed, uint64_t env, uint64_t step) {
    const uint64_t h = mix64(mix64(mix64(seed) ^ env) ^ step);
    return (double)(h >> 11) * 0x1.0p-53;
}

static int logits_finite(const float* logits) {
    for (int a = 0; a < EVAL_ACTIONS; a++) {
        if (!isfinite(logits[a])) return 0;
    }
    return 1;
}

// Inverse CDF over softmax(logits), computed in double; a draw past the last bin picks the last action.
static int sample_action(const float* logits, double u) {
    double m = logits[0];
    for (int a = 1; a < EVAL_ACTIONS; a++) m = logits[a] > m ? logits[a] : m;
    double w[EVAL_ACTIONS], total = 0.0;
    for (int a = 0; a < EVAL_ACTIONS; a++) total += (w[a] = exp((double)logits[a] - m));
    double cum = 0.0;
    for (int a = 0; a < EVAL_ACTIONS; a++) {
        cum += w[a];
        if (u * total < cum) return a;
    }
    return EVAL_ACTIONS - 1;
}

static int cmp_double(const void* a, const void* b) {
    const double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static double quantile_sorted(const double* v, long n, double q) {  // linear interpolation (type 7)
    if (n == 1) return v[0];
    const double h = (double)(n - 1) * q;
    const long lo = (long)floor(h);
    const long hi = lo + 1 < n ? lo + 1 : lo;
    return v[lo] + (h - (double)lo) * (v[hi] - v[lo]);
}

static void report(const Options* o, const EvalPolicy* pol, const Episode* eps, long n, long agent_steps,
                   double wall_s, int max_score) {
    double* scores = malloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
    double sum = 0.0, frames = 0.0, steps = 0.0;
    long truncated = 0, at_max = 0;
    for (long i = 0; i < n; i++) {
        scores[i] = eps[i].score;
        sum += eps[i].score;
        frames += eps[i].frames;
        steps += eps[i].steps;
        truncated += eps[i].truncated;
        at_max += eps[i].score >= (double)max_score;
    }
    qsort(scores, (size_t)n, sizeof(double), cmp_double);
    const double mean = n ? sum / (double)n : NAN;
    double ss = 0.0;
    for (long i = 0; i < n; i++) ss += (scores[i] - mean) * (scores[i] - mean);
    printf("{\"tool\": \"breakout_eval\", \"policy_kind\": \"%s\", \"policy\": \"%s\", ", eval_policy_kind(pol),
           o->policy);
    printf("\"protocol\": \"%s\", \"envs\": %d, \"episodes_per_env\": %d, \"stop_after\": %ld, ",
           o->stop_after ? "stop_after" : "fixed", o->envs, o->stop_after ? 0 : o->episodes_per_env, o->stop_after);
    printf("\"seed\": %llu, \"max_steps\": %d, \"episodes\": %ld, \"truncated\": %ld, \"max_score_episodes\": %ld, ",
           (unsigned long long)o->seed, o->max_steps, n, truncated, at_max);
    if (n) {
        printf("\"score_mean\": %.9g, \"score_sd\": %.9g, \"score_min\": %.9g, \"score_q25\": %.9g, ", mean,
               n > 1 ? sqrt(ss / (double)(n - 1)) : 0.0, scores[0], quantile_sorted(scores, n, 0.25));
        printf("\"score_median\": %.9g, \"score_q75\": %.9g, \"score_max\": %.9g, ", quantile_sorted(scores, n, 0.5),
               quantile_sorted(scores, n, 0.75), scores[n - 1]);
        printf("\"frames_mean\": %.9g, \"steps_mean\": %.9g, ", frames / (double)n, steps / (double)n);
    }
    printf("\"agent_steps\": %ld, \"wall_s\": %.3f}\n", agent_steps, wall_s);
    free(scores);
}

static void write_csv(const char* path, const Episode* eps, long n) {
    FILE* f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path);
        exit(1);
    }
    fprintf(f, "env,episode,score,frames,steps,truncated\n");
    for (long i = 0; i < n; i++) {
        fprintf(f, "%d,%d,%.9g,%.9g,%d,%d\n", eps[i].env, eps[i].index, eps[i].score, eps[i].frames, eps[i].steps,
                eps[i].truncated);
    }
    if (fclose(f) != 0) {
        fprintf(stderr, "cannot finish writing %s\n", path);
        exit(1);
    }
}

// Checks the sampler's action frequencies against softmax probabilities and the quantile rule on known cases.
static int self_test(void) {
    int failures = 0;
    const float logits[EVAL_ACTIONS] = {0.0f, 0.69314718f, 1.09861229f};  // probabilities 1/6, 2/6, 3/6
    const double p[EVAL_ACTIONS] = {1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0};
    const long draws = 1000000;
    long counts[EVAL_ACTIONS] = {0};
    for (long k = 0; k < draws; k++) counts[sample_action(logits, unit_draw(11, 3, (uint64_t)k))]++;
    for (int a = 0; a < EVAL_ACTIONS; a++) {
        const double se = sqrt(p[a] * (1.0 - p[a]) / (double)draws), f = (double)counts[a] / (double)draws;
        if (fabs(f - p[a]) > 5.0 * se) {
            fprintf(stderr, "sampler: action %d frequency %.6f, expected %.6f\n", a, f, p[a]);
            failures++;
        }
    }
    const float tie[EVAL_ACTIONS] = {2.0f, 2.0f, 2.0f};
    if (sample_action(tie, 0.0) != 0 || sample_action(tie, 0.999999) != 2 || sample_action(tie, 0.5) != 1) {
        fprintf(stderr, "sampler: equal logits must split [0, 1) into thirds in action order\n");
        failures++;
    }
    const float huge[EVAL_ACTIONS] = {-1e30f, 80.0f, -80.0f};
    if (sample_action(huge, 0.999999999) != 1) {
        fprintf(stderr, "sampler: a dominant logit must win\n");
        failures++;
    }
    const double v[] = {1.0, 2.0, 3.0, 4.0};
    if (quantile_sorted(v, 4, 0.5) != 2.5 || quantile_sorted(v, 4, 0.25) != 1.75 || quantile_sorted(v, 1, 0.9) != 1.0) {
        fprintf(stderr, "quantile: type-7 interpolation is wrong\n");
        failures++;
    }
    if (unit_draw(1, 2, 3) == unit_draw(1, 2, 4) || unit_draw(1, 2, 3) != unit_draw(1, 2, 3)) {
        fprintf(stderr, "unit_draw: must be a pure function of its key\n");
        failures++;
    }
    printf("{\"self_test\": \"%s\", \"failures\": %d, \"sampler_counts\": [%ld, %ld, %ld]}\n",
           failures ? "fail" : "pass", failures, counts[0], counts[1], counts[2]);
    return failures ? 1 : 0;
}

int main(int argc, char** argv) {
    const Options o = parse(argc, argv);
    char default_ini[4096], env_ini[4096], err[1024] = "";
    snprintf(default_ini, sizeof default_ini, "%s/default.ini", o.ini_dir);
    snprintf(env_ini, sizeof env_ini, "%s/breakout.ini", o.ini_dir);
    if (bref_create(o.envs, default_ini, env_ini) != 0) {
        fprintf(stderr, "cannot set up Breakout from %s and %s\n", default_ini, env_ini);
        return 1;
    }
    BrefConfig cfg;
    bref_get_config(&cfg);
    EvalPolicy* pol = eval_policy_open(o.policy, o.envs, &o.popt, err, sizeof err);
    if (!pol) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    const int n = o.envs;
    for (int i = 0; i < n; i++) {  // held-out launch coin flips: xorshift32 state from the eval seed (never 0)
        BrefState s;
        bref_get_state(i, &s);
        uint32_t r = (uint32_t)mix64(mix64(o.seed ^ 0x5eed5eed5eed5eedull) ^ (uint64_t)i);
        s.rng = r ? r : 1u;
        bref_set_state(i, &s);
    }
    bref_reset_all();

    float* obs = malloc(sizeof(float) * (size_t)n * EVAL_OBS);
    float* logits = malloc(sizeof(float) * (size_t)n * EVAL_ACTIONS);
    float* actions = calloc((size_t)n, sizeof(float));
    uint8_t* first = malloc((size_t)n);
    uint8_t* active = malloc((size_t)n);
    int* done_eps = calloc((size_t)n, sizeof(int));
    int* ep_steps = calloc((size_t)n, sizeof(int));
    uint64_t* env_step = calloc((size_t)n, sizeof(uint64_t));
    BrefLog* prev = calloc((size_t)n, sizeof(BrefLog));
    memset(first, 1, (size_t)n);
    memset(active, 1, (size_t)n);
    long cap = o.stop_after ? o.stop_after + n : (long)n * o.episodes_per_env;
    Episode* eps = malloc(sizeof(Episode) * (size_t)cap);
    long n_eps = 0, agent_steps = 0;
    int n_active = n;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    while (n_active > 0 && !(o.stop_after && n_eps >= o.stop_after)) {
        const uint16_t* bits = bref_obs_bits();
        for (long k = 0; k < (long)n * EVAL_OBS; k++) {
            const uint32_t w = (uint32_t)bits[k] << 16;
            memcpy(&obs[k], &w, sizeof w);
        }
        eval_policy_forward(pol, obs, first, logits);
        for (int i = 0; i < n; i++) {
            if (active[i] && !logits_finite(logits + (size_t)i * EVAL_ACTIONS)) {
                printf("{\"tool\": \"breakout_eval\", \"policy_kind\": \"%s\", \"policy\": \"%s\", "
                       "\"error\": \"nonfinite_logits\", \"env\": %d, \"env_step\": %llu, \"seed\": %llu}\n",
                       eval_policy_kind(pol), o.policy, i, (unsigned long long)env_step[i],
                       (unsigned long long)o.seed);
                fprintf(stderr, "policy gave a non-finite logit (env %d, step %llu): it has no score\n", i,
                        (unsigned long long)env_step[i]);
                return EXIT_NONFINITE;
            }
        }
        for (int i = 0; i < n; i++) {
            actions[i] = active[i]
                ? (float)sample_action(logits + (size_t)i * EVAL_ACTIONS, unit_draw(o.seed, (uint64_t)i, env_step[i]))
                : 0.0f;
            env_step[i] += active[i];
        }
        bref_step_all(actions);
        const float* term = bref_terminals();
        for (int i = 0; i < n; i++) {
            first[i] = term[i] > 0.5f;
            if (!active[i]) continue;
            agent_steps++;
            ep_steps[i]++;
            BrefLog lg;
            bref_get_log(i, &lg);
            if (lg.n > prev[i].n) {  // an episode ended this step; upstream logged its score and length
                if (n_eps < cap) {
                    eps[n_eps++] = (Episode){i, done_eps[i], ep_steps[i], 0, lg.score - prev[i].score,
                                             lg.episode_length - prev[i].episode_length};
                }
                prev[i] = lg;
                ep_steps[i] = 0;
                done_eps[i]++;
                if (!o.stop_after && done_eps[i] >= o.episodes_per_env) {
                    active[i] = 0;
                    n_active--;
                }
            } else if (ep_steps[i] >= o.max_steps) {
                BrefState s;
                bref_get_state(i, &s);
                if (n_eps < cap) eps[n_eps++] = (Episode){i, done_eps[i], ep_steps[i], 1, s.score, s.tick};
                active[i] = 0;
                n_active--;
            }
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double wall = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    report(&o, pol, eps, n_eps, agent_steps, wall, cfg.max_score);
    if (o.episodes_csv) write_csv(o.episodes_csv, eps, n_eps);

    eval_policy_close(pol);
    bref_destroy();
    free(obs), free(logits), free(actions), free(first), free(active), free(done_eps), free(ep_steps);
    free(env_step), free(prev), free(eps);
    return 0;
}
