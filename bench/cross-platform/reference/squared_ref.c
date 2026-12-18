// Portable reference for PufferLib's Squared. See squared_ref.h.
//
// ocean/squared/squared.h is compiled verbatim, with one substitution made by the preprocessor: its call to rand_r
// goes to sref_glibc_rand_r below. Restated from src/pufferl.cu, which cannot be compiled without CUDA: env creation
// and seeding (env_setup), the first reset (env_restart) and the step loop of a CPU worker (vec_thread_main). Upstream
// runs the reset and step loops as OpenMP parallel-fors over envs; envs share no state, so a plain loop computes the
// same result. The action mask, which squared.h never reads, is left as puf_init sets it (NULL).
#include <stdlib.h>  // included before the rename, so a host declaration of rand_r keeps its own name
#include <string.h>

#include "squared_ref.h"

#define rand_r sref_glibc_rand_r
#include "pufferlib/ocean/squared/squared.h"
#undef rand_r

_Static_assert(SREF_OBS_SIZE == OBS_SIZE, "observation size");
_Static_assert(NUM_ATNS == 1, "one action per agent");
_Static_assert(sizeof(obs_t) == 1, "byte observations");
_Static_assert(sizeof(unsigned int) == 4, "rand_r keeps a 32-bit state");

static struct {
    Env* envs;
    int n;
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
} R;

// glibc's rand_r (stdlib/rand_r.c, unchanged since 1996): three steps of the 32-bit LCG
// next = next * 1103515245 + 12345, taking bits 16-26 of the first state, then bits 16-25 of the second and of the
// third, for a result in [0, 2^31). The third state becomes the new seed.
int sref_glibc_rand_r(unsigned int* seed) {
    unsigned int next = *seed;
    next = next * 1103515245u + 12345u;
    int result = (int)((next / 65536u) % 2048u);
    next = next * 1103515245u + 12345u;
    result = (result << 10) ^ (int)((next / 65536u) % 1024u);
    next = next * 1103515245u + 12345u;
    result = (result << 10) ^ (int)((next / 65536u) % 1024u);
    *seed = next;
    return result;
}

// squared.h's action enum, cell codes and sizes are variables and macros; the reference's API restates them.
static int sref_constants_match(void) {
    static const int act_sizes[] = ACT_SIZES;
    return sizeof(act_sizes) / sizeof(act_sizes[0]) == 1 && act_sizes[0] == SREF_NUM_ACTIONS
        && NOOP == SREF_NOOP && DOWN == SREF_DOWN && UP == SREF_UP && LEFT == SREF_LEFT && RIGHT == SREF_RIGHT
        && EMPTY == SREF_EMPTY && AGENT == SREF_AGENT && TARGET == SREF_TARGET;
}

void sref_destroy(void) {
    free(R.envs);
    free(R.observations);
    free(R.actions);
    free(R.rewards);
    free(R.terminals);
    memset(&R, 0, sizeof(R));
}

int sref_create(int n, const char* default_ini, const char* env_ini) {
    if (!sref_constants_match()) {
        return SREF_ERR_CONSTANTS;
    }
    if (n <= 0) {
        return SREF_ERR_ALLOC;
    }
    sref_destroy();
    R.n = n;
    R.envs = (Env*)calloc((size_t)n, sizeof(Env));
    R.observations = (obs_t*)calloc((size_t)n * OBS_SIZE, sizeof(obs_t));
    R.actions = (float*)calloc((size_t)n * NUM_ATNS, sizeof(float));
    R.rewards = (float*)calloc((size_t)n, sizeof(float));
    R.terminals = (float*)calloc((size_t)n, sizeof(float));
    if (!R.envs || !R.observations || !R.actions || !R.rewards || !R.terminals) {
        sref_destroy();
        return SREF_ERR_ALLOC;
    }

    // puf_ini_load_env: default.ini, then the env's file over it.
    Ini ini = {0};
    puf_ini_load_file(&ini, default_ini);
    puf_ini_load_file(&ini, env_ini);
    Dict* env_kwargs = puf_ini_section(&ini, "env", 0);

    int status = SREF_OK;
    for (int i = 0; i < n; i++) {
        Env* e = &R.envs[i];
        e->rng = (unsigned int)i;  // pufferl.cu:1001
        puf_init(e, env_kwargs);
        if (e->num_agents != 1 || e->size * e->size != OBS_SIZE) {
            status = SREF_ERR_CONFIG;
        }
        // pufferl.cu:1077-1080: with one policy, env i's agent owns row i of each buffer.
        e->agents[0].observations = R.observations + (size_t)i * OBS_SIZE;
        e->agents[0].actions = R.actions + (size_t)i * NUM_ATNS;
        e->agents[0].rewards = R.rewards + i;
        e->agents[0].terminals = R.terminals + i;
    }
    puf_ini_free(&ini);
    if (status != SREF_OK) {
        sref_destroy();
    }
    return status;
}

int sref_num_envs(void) {
    return R.n;
}

int sref_grid_size(void) {
    return R.n > 0 ? R.envs[0].size : 0;
}

void sref_reset_all(void) {
    for (int i = 0; i < R.n; i++) {
        puf_reset(&R.envs[i]);
    }
}

void sref_step_all(const float* actions) {
    memcpy(R.actions, actions, (size_t)R.n * NUM_ATNS * sizeof(float));
    // pufferl.cu:1178-1179: the worker zeroes its rewards and terminals before stepping.
    memset(R.rewards, 0, (size_t)R.n * sizeof(float));
    memset(R.terminals, 0, (size_t)R.n * sizeof(float));
    for (int i = 0; i < R.n; i++) {
        puf_step(&R.envs[i]);
    }
}

void sref_get_state(int i, SrefState* out) {
    const Env* e = &R.envs[i];
    *out = (SrefState){.r = e->r, .c = e->c, .tick = e->tick, .rng = e->rng};
}

void sref_set_state(int i, const SrefState* in) {
    Env* e = &R.envs[i];
    e->r = in->r;
    e->c = in->c;
    e->tick = in->tick;
    e->rng = in->rng;
}

unsigned char* sref_observations(void) {
    return R.observations;
}

const float* sref_rewards(void) {
    return R.rewards;
}

const float* sref_terminals(void) {
    return R.terminals;
}

void sref_get_log(int i, SrefLog* out) {
    const Log* l = &R.envs[i].log;
    *out = (SrefLog){
        .perf = l->perf, .score = l->score, .episode_return = l->episode_return,
        .episode_length = l->episode_length, .n = l->n,
    };
}

void sref_take_log(int i, SrefLog* out) {
    sref_get_log(i, out);
    memset(&R.envs[i].log, 0, sizeof(Log));
}
