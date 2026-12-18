// Checks that a policy gives each env the same logits whatever batch it is evaluated in.
//
// The evaluator runs all envs as one batch, and MetalPuffer's runtime evaluates 4 envs at a time with SIMD and the
// rest one at a time, so an env's logits could depend on its position or on the batch size. This runs the same
// synthetic observation sequence for envs 0..SMALL-1 in a batch of SMALL and in a batch of LARGE (where they sit in
// different SIMD groups) and compares every logit bit for bit, including the recurrent state across steps and
// episode starts.
//
// Usage: eval_logits <policy spec> [steps] [--puffer-hidden H] [--puffer-layers L]
// Prints one JSON object; exits 0 when every logit matches, 1 when any differs, 2 on a usage or load error.
#include "eval_policy.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SMALL 7  // one SIMD group of 4 plus a remainder of 3
#define LARGE 64
#define DEFAULT_STEPS 256
#define EPISODE_START_EVERY 37  // about how often an env starts a new episode in the synthetic sequence

static uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// Observation d of env e at step t: a value in [0, 1) that depends only on (e, t, d), never on the batch.
static float synthetic_obs(int env, int step, int dim) {
    uint64_t h = mix64(mix64(mix64((uint64_t)env) ^ (uint64_t)step) ^ (uint64_t)dim);
    return (float)(h >> 40) / (float)(1u << 24);
}

static uint8_t synthetic_first(int env, int step) {
    return step == 0 || mix64(((uint64_t)env << 32) ^ (uint64_t)step) % EPISODE_START_EVERY == 0;
}

static void fill(int n, int step, float* obs, uint8_t* first) {
    for (int e = 0; e < n; e++) {
        first[e] = synthetic_first(e, step);
        for (int d = 0; d < EVAL_OBS; d++) obs[(size_t)e * EVAL_OBS + d] = synthetic_obs(e, step, d);
    }
}

static int parse_int(const char* s, int* out) {
    char* end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v <= 0 || v > 1000000) return 0;
    *out = (int)v;
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: eval_logits <policy spec> [steps] [--puffer-hidden H] [--puffer-layers L]\n");
        return 2;
    }
    const char* spec = argv[1];
    int steps = DEFAULT_STEPS;
    EvalPolicyOptions opt = {.puffer_hidden = 32, .puffer_layers = 4};
    for (int i = 2; i < argc; i++) {
        int ok;
        if (strcmp(argv[i], "--puffer-hidden") == 0 && i + 1 < argc) ok = parse_int(argv[++i], &opt.puffer_hidden);
        else if (strcmp(argv[i], "--puffer-layers") == 0 && i + 1 < argc) ok = parse_int(argv[++i], &opt.puffer_layers);
        else ok = parse_int(argv[i], &steps);
        if (!ok) {
            fprintf(stderr, "eval_logits: bad argument '%s'\n", argv[i]);
            return 2;
        }
    }

    char err[512] = {0};
    EvalPolicy* small = eval_policy_open(spec, SMALL, &opt, err, sizeof err);
    EvalPolicy* large = small ? eval_policy_open(spec, LARGE, &opt, err, sizeof err) : NULL;
    float* obs_s = malloc(sizeof(float) * SMALL * EVAL_OBS);
    float* obs_l = malloc(sizeof(float) * LARGE * EVAL_OBS);
    float* log_s = malloc(sizeof(float) * SMALL * EVAL_ACTIONS);
    float* log_l = malloc(sizeof(float) * LARGE * EVAL_ACTIONS);
    uint8_t first_s[SMALL], first_l[LARGE];
    if (!small || !large || !obs_s || !obs_l || !log_s || !log_l) {
        fprintf(stderr, "eval_logits: %s\n", err[0] ? err : "out of memory");
        return 2;
    }

    long compared = 0, mismatches = 0, first_mismatch_step = -1;
    double max_abs_diff = 0.0, max_abs_logit = 0.0;
    for (int t = 0; t < steps; t++) {
        fill(SMALL, t, obs_s, first_s);
        fill(LARGE, t, obs_l, first_l);
        eval_policy_forward(small, obs_s, first_s, log_s);
        eval_policy_forward(large, obs_l, first_l, log_l);
        for (int k = 0; k < SMALL * EVAL_ACTIONS; k++) {
            compared++;
            max_abs_logit = fmax(max_abs_logit, fabs((double)log_s[k]));
            if (memcmp(&log_s[k], &log_l[k], sizeof(float)) != 0) {
                mismatches++;
                if (first_mismatch_step < 0) first_mismatch_step = t;
                max_abs_diff = fmax(max_abs_diff, fabs((double)log_s[k] - (double)log_l[k]));
            }
        }
    }
    printf("{\"policy_kind\": \"%s\", \"small_batch\": %d, \"large_batch\": %d, \"steps\": %d, \"compared\": %ld, "
           "\"mismatches\": %ld, \"first_mismatch_step\": %ld, \"max_abs_diff\": %.9g, \"max_abs_logit\": %.9g}\n",
           eval_policy_kind(small), SMALL, LARGE, steps, compared, mismatches, first_mismatch_step, max_abs_diff,
           max_abs_logit);
    eval_policy_close(small);
    eval_policy_close(large);
    free(obs_s);
    free(obs_l);
    free(log_s);
    free(log_l);
    return mismatches ? 1 : 0;
}
