// Portable reference for PufferLib's CUDA Breakout. See breakout_ref.h.
// The physics, observation and kernel code below comes verbatim from the pinned breakout.cu (the Makefile cuts
// the file before its renderer). Restated here: the launch loops of puf_reset/puf_step and the state setup of
// puf_vec_create, which need cudaMalloc and the <<<>>> launch syntax.
//
// sinf and cosf are routed through a hook (bref_sinf/bref_cosf below). By default it calls the host libm, so the
// code computes exactly what the verbatim source computes. A parity test can record the arguments of a step and
// rerun it with another implementation's values (bref_trig_*), to separate trig rounding from everything else.
#include <math.h>
static float bref_sinf(float x);
static float bref_cosf(float x);
#define sinf(x) bref_sinf(x)
#define cosf(x) bref_cosf(x)
#include "breakout_cu_cut.c"
#undef sinf
#undef cosf

#include "breakout_ref.h"

static struct {
    Env* envs;
    int n;
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    GpuBreakoutConfig cfg;
} R;

_Static_assert(BREF_OBS_SIZE == OBS_SIZE, "observation size");
_Static_assert(BREF_BRICK_WORDS == BREAKOUT_GPU_BRICK_WORDS, "brick mask words");
_Static_assert(sizeof(obs_t) == sizeof(uint16_t), "bf16 observation");

int bref_create(int n, const char* default_ini, const char* env_ini) {
    Ini ini = {0};
    puf_ini_load_file(&ini, default_ini);
    puf_ini_load_file(&ini, env_ini);
    gpu_breakout_host_fill_config(&R.cfg, puf_ini_section(&ini, "env", 0));
    puf_ini_free(&ini);
    d_bcfg = R.cfg;

    R.n = n;
    R.envs = (Env*)calloc(n, sizeof(Env));
    R.observations = (obs_t*)calloc((size_t)n * OBS_SIZE, sizeof(obs_t));
    R.actions = (float*)calloc((size_t)n * NUM_ATNS, sizeof(float));
    R.rewards = (float*)calloc(n, sizeof(float));
    R.terminals = (float*)calloc(n, sizeof(float));
    if (!R.envs || !R.observations || !R.actions || !R.rewards || !R.terminals) {
        return 1;
    }
    // puf_vec_create: rng = index + 1 and num_balls = -1; everything else zero (calloc).
    for (int i = 0; i < n; i++) {
        R.envs[i].rng = (unsigned int)(i + 1);
        R.envs[i].num_balls = -1;
        R.envs[i].num_agents = 1;
    }
    return 0;
}

void bref_destroy(void) {
    free(R.envs);
    free(R.observations);
    free(R.actions);
    free(R.rewards);
    free(R.terminals);
    memset(&R, 0, sizeof(R));
}

void bref_get_config(BrefConfig* out) {
    const GpuBreakoutConfig* c = &R.cfg;
    *out = (BrefConfig){
        .width = c->width, .height = c->height, .brick_width = c->brick_width, .brick_height = c->brick_height,
        .brick_rows = c->brick_rows, .brick_cols = c->brick_cols, .num_bricks = c->num_bricks,
        .ball_width = c->ball_width, .ball_height = c->ball_height, .paddle_height = c->paddle_height,
        .paddle_speed = c->paddle_speed, .initial_paddle_width = c->initial_paddle_width,
        .initial_ball_speed = c->initial_ball_speed, .max_ball_speed = c->max_ball_speed,
        .max_score = c->max_score, .half_max_score = c->half_max_score, .frameskip = c->frameskip,
        .continuous = c->continuous,
    };
}

// One launch of breakout_grid(n * 8) blocks of BREAKOUT_BLOCK threads, as puf_reset and puf_step issue it.
void bref_reset_all(void) {
    int threads = R.n * BREAKOUT_THREADS_PER_ENV;
    int grid = breakout_grid(threads);
    blockDim.x = BREAKOUT_BLOCK;
    for (int b = 0; b < grid; b++) {
        for (int t = 0; t < BREAKOUT_BLOCK; t++) {
            blockIdx.x = (unsigned int)b;
            threadIdx.x = (unsigned int)t;
            gpu_breakout_reset_kernel(R.envs, R.observations, R.rewards, R.terminals, R.n);
        }
    }
}

void bref_step_all(const float* actions) {
    memcpy(R.actions, actions, (size_t)R.n * NUM_ATNS * sizeof(float));
    int threads = R.n * BREAKOUT_THREADS_PER_ENV;
    int grid = breakout_grid(threads);
    blockDim.x = BREAKOUT_BLOCK;
    for (int b = 0; b < grid; b++) {
        for (int t = 0; t < BREAKOUT_BLOCK; t++) {
            blockIdx.x = (unsigned int)b;
            threadIdx.x = (unsigned int)t;
            gpu_breakout_step_kernel(R.envs, R.actions, R.observations, R.rewards, R.terminals, 0, R.n);
        }
    }
}

void bref_get_state(int i, BrefState* out) {
    const Env* e = &R.envs[i];
    *out = (BrefState){
        .paddle_x = e->paddle_x, .paddle_y = e->paddle_y, .ball_x = e->ball_x, .ball_y = e->ball_y,
        .ball_vx = e->ball_vx, .ball_vy = e->ball_vy, .paddle_width = e->paddle_width, .ball_speed = e->ball_speed,
        .score = e->score, .balls_fired = e->balls_fired, .hits = e->hits, .num_balls = e->num_balls,
        .tick = e->tick, .rng = e->rng,
    };
    memcpy(out->brick_mask, e->brick_mask, sizeof(out->brick_mask));
}

void bref_set_state(int i, const BrefState* in) {
    Env* e = &R.envs[i];
    e->paddle_x = in->paddle_x;
    e->paddle_y = in->paddle_y;
    e->ball_x = in->ball_x;
    e->ball_y = in->ball_y;
    e->ball_vx = in->ball_vx;
    e->ball_vy = in->ball_vy;
    e->paddle_width = in->paddle_width;
    e->ball_speed = in->ball_speed;
    e->score = in->score;
    e->balls_fired = in->balls_fired;
    e->hits = in->hits;
    e->num_balls = in->num_balls;
    e->tick = in->tick;
    e->rng = in->rng;
    memcpy(e->brick_mask, in->brick_mask, sizeof(e->brick_mask));
}

void bref_get_log(int i, BrefLog* out) {
    const Log* l = &R.envs[i].log;
    *out = (BrefLog){
        .perf = l->perf, .score = l->score, .episode_return = l->episode_return,
        .episode_length = l->episode_length, .n = l->n,
    };
}

void bref_set_log(int i, const BrefLog* in) {
    Log* l = &R.envs[i].log;
    l->perf = in->perf;
    l->score = in->score;
    l->episode_return = in->episode_return;
    l->episode_length = in->episode_length;
    l->n = in->n;
}

const uint16_t* bref_obs_bits(void) {
    return (const uint16_t*)R.observations;
}

const float* bref_rewards(void) {
    return R.rewards;
}

const float* bref_terminals(void) {
    return R.terminals;
}

// Trig hook. Recorded arguments are kept once each; overrides map an argument's bits to (sin, cos).
#define BREF_TRIG_CAP (1 << 20)

static struct {
    int recording;
    int n_recorded;
    float recorded[BREF_TRIG_CAP];
    int n_override;
    uint32_t keys[2 * BREF_TRIG_CAP];
    float sin_vals[2 * BREF_TRIG_CAP];
    float cos_vals[2 * BREF_TRIG_CAP];
    uint8_t used[2 * BREF_TRIG_CAP];
    long override_misses;
} T;

static uint32_t bref_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static int bref_slot(uint32_t key) {
    uint32_t h = key * 2654435761u;
    int slot = (int)(h & (2 * BREF_TRIG_CAP - 1));
    while (T.used[slot] && T.keys[slot] != key) {
        slot = (slot + 1) & (2 * BREF_TRIG_CAP - 1);
    }
    return slot;
}

static void bref_trig_note(float x) {
    if (!T.recording || T.n_recorded >= BREF_TRIG_CAP) {
        return;
    }
    for (int i = T.n_recorded - 1; i >= 0 && i >= T.n_recorded - 4; i--) {
        if (bref_bits(T.recorded[i]) == bref_bits(x)) {
            return;  // sin and cos of the same angle come in pairs
        }
    }
    T.recorded[T.n_recorded++] = x;
}

static float bref_sinf(float x) {
    bref_trig_note(x);
    if (T.n_override) {
        int s = bref_slot(bref_bits(x));
        if (T.used[s]) {
            return T.sin_vals[s];
        }
        T.override_misses++;
    }
    return sinf(x);
}

static float bref_cosf(float x) {
    bref_trig_note(x);
    if (T.n_override) {
        int s = bref_slot(bref_bits(x));
        if (T.used[s]) {
            return T.cos_vals[s];
        }
        T.override_misses++;
    }
    return cosf(x);
}

void bref_trig_record(int on) {
    T.recording = on;
    if (on) {
        T.n_recorded = 0;
    }
}

int bref_trig_recorded(const float** args) {
    *args = T.recorded;
    return T.n_recorded;
}

void bref_trig_override(int n, const float* args, const float* sin_vals, const float* cos_vals) {
    memset(T.used, 0, sizeof(T.used));
    T.n_override = 0;
    for (int i = 0; i < n && i < BREF_TRIG_CAP; i++) {
        int s = bref_slot(bref_bits(args[i]));
        T.used[s] = 1;
        T.keys[s] = bref_bits(args[i]);
        T.sin_vals[s] = sin_vals[i];
        T.cos_vals[s] = cos_vals[i];
        T.n_override++;
    }
}

long bref_trig_override_misses(void) {
    return T.override_misses;
}
