// Portable reference for PufferLib's CUDA Breakout (ocean/breakout/breakout.cu at the pinned commit).
// breakout_ref.c compiles the upstream file verbatim on the CPU, up to its renderer, and runs its two kernels
// by emulating each launch thread by thread. Only the launch loop and puf_vec_create's state setup are restated.
#pragma once
#include <stdint.h>

#define BREF_OBS_SIZE 118
#define BREF_BRICK_WORDS 4

// One env's simulation state, field for field from breakout.cu's Env (its trainer-facing fields are omitted).
typedef struct {
    float paddle_x, paddle_y, ball_x, ball_y, ball_vx, ball_vy, paddle_width, ball_speed;
    int32_t score, balls_fired, hits, num_balls, tick;
    uint32_t rng;
    uint32_t brick_mask[BREF_BRICK_WORDS];  // bit set = destroyed
} BrefState;

typedef struct {
    float perf, score, episode_return, episode_length, n;  // upstream Log accumulators
} BrefLog;

// GpuBreakoutConfig as upstream fills it from the [env] section.
typedef struct {
    int width, height, brick_width, brick_height, brick_rows, brick_cols, num_bricks, ball_width, ball_height;
    float paddle_height, paddle_speed, initial_paddle_width, initial_ball_speed, max_ball_speed;
    int max_score, half_max_score, frameskip, continuous;
} BrefConfig;

// Loads default.ini then env.ini with upstream's parser and sets up n envs as puf_vec_create does
// (rng = index + 1, num_balls = -1). Returns 0 on success.
int bref_create(int n, const char* default_ini, const char* env_ini);
void bref_destroy(void);
void bref_get_config(BrefConfig* out);
void bref_reset_all(void);                 // upstream puf_reset: gpu_breakout_reset_kernel over all envs
void bref_step_all(const float* actions);  // upstream puf_step: gpu_breakout_step_kernel over all envs
void bref_get_state(int i, BrefState* out);
void bref_set_state(int i, const BrefState* in);
void bref_get_log(int i, BrefLog* out);
void bref_set_log(int i, const BrefLog* in);  // for reruns of a step (parity tests)
const uint16_t* bref_obs_bits(void);      // [n][118] bf16 bit patterns
const float* bref_rewards(void);
const float* bref_terminals(void);

// Trig hook for parity tests. By default sinf/cosf are the host libm's.
void bref_trig_record(int on);              // start (1, clears the list) or stop (0) recording sinf/cosf arguments
int bref_trig_recorded(const float** args);  // the distinct arguments recorded since the last bref_trig_record(1)
void bref_trig_override(int n, const float* args, const float* sin_vals, const float* cos_vals);  // n = 0 clears
long bref_trig_override_misses(void);       // calls whose argument had no override value
