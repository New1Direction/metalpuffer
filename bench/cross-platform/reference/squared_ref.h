// Portable reference for PufferLib's Squared (ocean/squared/squared.h at the pinned commit).
// squared_ref.c compiles the upstream header verbatim on the CPU and drives it the way PufferLib's trainer drives a
// CPU env (src/pufferl.cu): create and seed, reset every env once, then step every env per rollout step.
//
// Upstream calls rand_r. PufferLib runs on Linux, where that is glibc's rand_r; the reference substitutes glibc's
// algorithm (sref_glibc_rand_r) because the host's rand_r may be another generator (macOS's is).
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SREF_OBS_SIZE 121
#define SREF_NUM_ACTIONS 5

// Upstream's action order (squared.h:18-22) and cell codes (squared.h:24-26).
enum { SREF_NOOP = 0, SREF_DOWN = 1, SREF_UP = 2, SREF_LEFT = 3, SREF_RIGHT = 4 };
enum { SREF_EMPTY = 0, SREF_AGENT = 1, SREF_TARGET = 2 };

// The simulation fields of upstream's Env. The target is not among them: upstream keeps it only in the observation
// buffer, which is therefore part of an env's state (sref_observations).
typedef struct {
    int32_t r, c, tick;
    uint32_t rng;
} SrefState;

// Upstream's Log accumulators (squared.h:29-36).
typedef struct {
    float perf, score, episode_return, episode_length, n;
} SrefLog;

// Error codes of sref_create.
enum {
    SREF_OK = 0,
    SREF_ERR_ALLOC = 1,
    SREF_ERR_CONFIG = 2,     // [env] size does not give OBS_SIZE cells, or puf_init set num_agents != 1
    SREF_ERR_CONSTANTS = 3,  // squared.h's actions, cell codes or sizes differ from the values above
};

// Loads default.ini then env_ini with upstream's parser, as puf_ini_load_env does, and creates n envs as env_setup
// does (pufferl.cu:998-1005): zeroed, rng = env index, then puf_init with the [env] section. Each env's buffers are
// row i of [n][121] observations and [n] actions, rewards and terminals. Returns SREF_OK or an error code.
int sref_create(int n, const char* default_ini, const char* env_ini);
void sref_destroy(void);
int sref_num_envs(void);
int sref_grid_size(void);  // env->size as puf_init set it from [env] size

void sref_reset_all(void);                 // env_restart (pufferl.cu:1203-1212): puf_reset on every env
void sref_step_all(const float* actions);  // one step of the CPU worker (pufferl.cu:1178-1184)

void sref_get_state(int i, SrefState* out);
void sref_set_state(int i, const SrefState* in);
unsigned char* sref_observations(void);  // [n][121], written by the env; writable for tests and parity cases
const float* sref_rewards(void);
const float* sref_terminals(void);
void sref_get_log(int i, SrefLog* out);
void sref_take_log(int i, SrefLog* out);  // read the env's Log, then zero it, as vec_log(clear = 1) does

// glibc's rand_r, the generator the reference compiles in place of the host's rand_r.
int sref_glibc_rand_r(unsigned int* seed);

#ifdef __cplusplus
}
#endif
