// How the evaluation protocol plays a policy: its random draws, the held-out launch coin flips and the action
// sampler. Shared by the evaluator (breakout_eval.c, the reference env on the CPU) and the parity harnesses' native
// evaluation (parity/parity_core.hpp, each engine's own GPU env), so a policy is played the same way in both.
// Plain C99, header only.
#pragma once
#include <math.h>
#include <stdint.h>

#include "eval_policy.h"

#define EVAL_DEFAULT_MAX_STEPS 36000  // the step cap per episode: 108,000 frames at frameskip 3

static inline uint64_t eval_mix64(uint64_t z) {  // splitmix64 finalizer
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// A uniform draw in [0, 1) with 53 random bits, a pure function of (seed, env, step): env's draw for its step-th
// decision. Common random numbers: two envs with the same key draw the same value whatever their states.
static inline double eval_unit_draw(uint64_t seed, uint64_t env, uint64_t step) {
    const uint64_t h = eval_mix64(eval_mix64(eval_mix64(seed) ^ env) ^ step);
    return (double)(h >> 11) * 0x1.0p-53;
}

// Env env's xorshift32 state for the launch coin flips. Training seeds env i with i + 1; evaluation derives the
// state from the eval seed instead, so its coin flips are held out. Never 0, which xorshift32 cannot leave.
static inline uint32_t eval_env_rng(uint64_t seed, uint64_t env) {
    const uint32_t r = (uint32_t)eval_mix64(eval_mix64(seed ^ 0x5eed5eed5eed5eedull) ^ env);
    return r ? r : 1u;
}

static inline int eval_logits_finite(const float* logits) {
    for (int a = 0; a < EVAL_ACTIONS; a++) {
        if (!isfinite(logits[a])) return 0;
    }
    return 1;
}

// Inverse CDF over softmax(logits), computed in double; a draw past the last bin picks the last action.
static inline int eval_sample_action(const float* logits, double u) {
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
