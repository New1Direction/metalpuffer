// Tests of the portable reference: PufferLib's CUDA Breakout (breakout.cu, pinned) compiled verbatim on the CPU.
// Expected values are worked out by hand from the upstream source and config/breakout.ini, not from the harness.
// Build and run: make -C bench/cross-platform test-ref
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "breakout_ref.h"

static int failures = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        failures++; \
        printf("FAIL %s:%d: ", __FILE__, __LINE__); \
        printf(__VA_ARGS__); \
        printf("\n"); \
    } \
} while (0)

static const char* DEFAULT_INI = "reference/pufferlib/config/default.ini";
static const char* BREAKOUT_INI = "reference/pufferlib/config/breakout.ini";

static void test_config_comes_from_breakout_ini(void) {
    BrefConfig c;
    bref_get_config(&c);
    CHECK(c.width == 576 && c.height == 330, "screen %dx%d", c.width, c.height);
    CHECK(c.brick_rows == 6 && c.brick_cols == 18 && c.num_bricks == 108, "bricks %dx%d", c.brick_rows, c.brick_cols);
    CHECK(c.frameskip == 3, "frameskip %d", c.frameskip);
    // Rows 0-1 give 7 points, rows 2-3 give 4, rows 4-5 give 1: 36 * (7 + 4 + 1) = 432 per board.
    CHECK(c.half_max_score == 432 && c.max_score == 864, "scores %d %d", c.half_max_score, c.max_score);
    CHECK(c.initial_ball_speed == 256.0f && c.max_ball_speed == 448.0f && c.paddle_speed == 620.0f,
        "speeds %g %g %g", c.initial_ball_speed, c.max_ball_speed, c.paddle_speed);
}

static void test_reset_state_and_observations(void) {
    BrefState s;
    bref_get_state(0, &s);
    CHECK(s.paddle_x == 257.0f && s.paddle_y == 312.0f, "paddle %g %g", s.paddle_x, s.paddle_y);
    CHECK(s.ball_x == 272.0f && s.ball_y == 135.0f, "ball %g %g", s.ball_x, s.ball_y);
    CHECK(s.ball_vx == 0.0f && s.ball_vy == 0.0f, "velocity %g %g", s.ball_vx, s.ball_vy);
    CHECK(s.num_balls == 5 && s.score == 0 && s.tick == 0 && s.balls_fired == 0, "counters");
    CHECK(s.paddle_width == 62.0f && s.ball_speed == 256.0f, "paddle width %g speed %g", s.paddle_width, s.ball_speed);
    for (int i = 0; i < 4; i++) {
        BrefState e;
        bref_get_state(i, &e);
        CHECK(e.rng == (uint32_t)(i + 1), "env %d rng %u", i, e.rng);
        CHECK(e.brick_mask[0] == 0 && e.brick_mask[1] == 0 && e.brick_mask[2] == 0 && e.brick_mask[3] == 0,
            "env %d bricks", i);
    }
    const uint16_t* obs = bref_obs_bits();
    // obs[8] (num_balls / 5) and obs[9] (paddle_width / 62) stay 0: the kernels write observations with
    // BREAKOUT_THREADS_PER_ENV = 8 lanes and lane k writes scalar k, so scalars 8 and 9 are never written
    // (breakout.cu:192-217, 563-567, 596-600), and the trainer zeroes the buffer once (pufferl.cu:1884).
    // breakout.h's CPU env does write them.
    const uint16_t expect[10] = {0x3EE4, 0x3F72, 0x3EF2, 0x3ED1, 0, 0, 0, 0, 0, 0};
    for (int k = 0; k < 10; k++) {
        CHECK(obs[k] == expect[k], "obs[%d] = 0x%04X, expected 0x%04X", k, obs[k], expect[k]);
    }
    for (int k = 10; k < BREF_OBS_SIZE; k++) {
        CHECK(obs[k] == 0, "obs[%d] (brick) = 0x%04X", k, obs[k]);
    }
}

static void test_first_step_launches_the_ball_with_the_xorshift_coin(void) {
    float actions[4] = {0.0f, 0.0f, 2.0f, 1.0f};  // NOOP, NOOP, RIGHT, LEFT: ignored on the launch frame
    bref_step_all(actions);
    BrefState a, b;
    bref_get_state(0, &a);
    bref_get_state(1, &b);
    // xorshift32(1) = 270369 (odd: vx stays positive); xorshift32(2) = 540738 (even: vx flips).
    CHECK(a.rng == 270369u && b.rng == 540738u, "rng %u %u", a.rng, b.rng);
    CHECK(a.ball_vx > 0.0f && b.ball_vx < 0.0f, "vx %g %g", a.ball_vx, b.ball_vx);
    CHECK(a.tick == 3 && a.balls_fired == 1, "tick %d fired %d", a.tick, a.balls_fired);
    // Launch speed: 256 px/s at 60 Hz, angle pi/3.25 from vertical.
    float speed = 256.0f / 60.0f;
    CHECK(fabsf(a.ball_vx - speed * sinf(3.14159265f / 3.25f)) < 1e-5f, "vx %g", a.ball_vx);
    CHECK(fabsf(a.ball_vy - speed * cosf(3.14159265f / 3.25f)) < 1e-5f, "vy %g", a.ball_vy);
    CHECK(fabsf(a.ball_y - (135.0f + 3.0f * a.ball_vy)) < 1e-4f, "y %g", a.ball_y);
    // Frames 2 and 3 move the paddle: env 2 right, env 3 left, by 620/60 px per frame.
    BrefState c, d;
    bref_get_state(2, &c);
    bref_get_state(3, &d);
    CHECK(fabsf(c.paddle_x - (257.0f + 2.0f * 620.0f / 60.0f)) < 1e-4f, "right paddle %g", c.paddle_x);
    CHECK(fabsf(d.paddle_x - (257.0f - 2.0f * 620.0f / 60.0f)) < 1e-4f, "left paddle %g", d.paddle_x);
    CHECK(bref_rewards()[0] == 0.0f && bref_terminals()[0] == 0.0f, "reward or terminal on launch");
    CHECK(bref_obs_bits()[6] == 0x3E4D, "obs[6] balls_fired/5 = 0x%04X", bref_obs_bits()[6]);
}

static void test_brick_hit_from_below_scores_and_bounces(void) {
    // Ball touching the underside of brick (row 5, col 0) = index 90, moving straight up at 2 px per frame.
    BrefState s;
    bref_get_state(0, &s);
    s.ball_x = 0.0f;
    s.ball_y = 123.0f;
    s.ball_vx = 0.0f;
    s.ball_vy = -2.0f;
    s.balls_fired = 1;
    bref_set_state(0, &s);
    float actions[4] = {0};
    bref_step_all(actions);
    bref_get_state(0, &s);
    CHECK(s.score == 1, "score %d (row 5 is worth 1)", s.score);
    CHECK(bref_rewards()[0] == 1.0f, "reward %g", bref_rewards()[0]);
    CHECK((s.brick_mask[2] >> 26) & 1u, "brick 90 not destroyed: mask[2] = 0x%08X", s.brick_mask[2]);
    // Frame 1: t = 0.5 to the brick, the ball is placed at y = 122 with vy = +2; frames 2-3 move it to 126.
    CHECK(s.ball_vy == 2.0f && s.ball_y == 126.0f, "after bounce y %g vy %g", s.ball_y, s.ball_vy);
    CHECK(bref_obs_bits()[10 + 90] == 0x3F80, "obs of destroyed brick 0x%04X", bref_obs_bits()[10 + 90]);
}

static void test_last_ball_lost_mid_frameskip_resets_inside_the_step(void) {
    BrefState s;
    bref_get_state(1, &s);
    s.num_balls = 0;
    s.ball_x = 0.0f;
    s.ball_y = 300.0f;
    s.ball_vx = 0.0f;
    s.ball_vy = 10.0f;
    s.balls_fired = 1;
    s.tick = 50;
    bref_set_state(1, &s);
    BrefLog before;
    bref_get_log(1, &before);
    float actions[4] = {0};
    bref_step_all(actions);
    bref_get_state(1, &s);
    BrefLog after;
    bref_get_log(1, &after);
    // Frame 1: y 310. Frame 2: y 320 >= paddle bottom 320, the ball is lost, num_balls -1: terminal, log, reset.
    // Frame 3 runs on the fresh episode: tick 1 and the ball is launched again.
    CHECK(bref_terminals()[1] == 1.0f, "terminal %g", bref_terminals()[1]);
    CHECK(s.num_balls == 5 && s.score == 0 && s.tick == 1 && s.balls_fired == 1, "after reset: balls %d tick %d fired %d",
        s.num_balls, s.tick, s.balls_fired);
    CHECK(after.n - before.n == 1.0f, "episodes logged %g", after.n - before.n);
    CHECK(after.episode_length - before.episode_length == 52.0f, "episode length in frames %g",
        after.episode_length - before.episode_length);
}

int main(void) {
    if (bref_create(4, DEFAULT_INI, BREAKOUT_INI) != 0) {
        printf("FAIL: bref_create\n");
        return 1;
    }
    bref_reset_all();
    test_config_comes_from_breakout_ini();
    test_reset_state_and_observations();
    test_first_step_launches_the_ball_with_the_xorshift_coin();
    test_brick_hit_from_below_scores_and_bounces();
    test_last_ball_lost_mid_frameskip_resets_inside_the_step();
    bref_destroy();
    if (failures) {
        printf("%d check(s) failed\n", failures);
        return 1;
    }
    printf("test_breakout_ref: all checks passed\n");
    return 0;
}
