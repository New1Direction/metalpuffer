// Inputs and comparisons shared by the Breakout parity harnesses (Metal: breakout_parity.mm; CUDA:
// ../cuda/breakout_parity_cuda.cu). Plain C99 so every harness generates the same actions and states.
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "breakout_ref.h"

#define PAR_NOOP 0
#define PAR_LEFT 1
#define PAR_RIGHT 2

static inline uint64_t par_mix(uint64_t x) {  // splitmix64 finalizer
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

static inline uint64_t par_key(uint64_t seed, uint64_t a, uint64_t b) {
    return par_mix(par_mix(par_mix(seed) ^ a) ^ b);
}

static inline float par_unit(uint64_t r) {  // [0, 1) with 24 random bits
    return (float)(r >> 40) * (1.0f / 16777216.0f);
}

// Policies. random and sticky ignore the state, so two implementations get the same actions for the same
// (seed, env, step) even after their states diverge. tracker follows the ball, which reaches deep game states
// (both boards cleared, top speed, the max-score terminal). mixed assigns them by env index.
enum { PAR_POLICY_RANDOM = 0, PAR_POLICY_STICKY = 1, PAR_POLICY_TRACKER = 2, PAR_POLICY_MIXED = 3 };

static inline int par_tracker_action(const BrefState* s, uint64_t r) {
    if (par_unit(r) < 0.05f) {
        return (int)((r >> 8) % 3u);
    }
    float ball_center = s->ball_x + 16.0f;
    float paddle_center = s->paddle_x + 0.5f * s->paddle_width;
    float deadband = 0.25f * s->paddle_width * par_unit(par_mix(r));
    if (ball_center > paddle_center + deadband) {
        return PAR_RIGHT;
    }
    if (ball_center < paddle_center - deadband) {
        return PAR_LEFT;
    }
    return PAR_NOOP;
}

// prev holds each env's last action for the sticky policy and is updated in place.
static inline int par_action(int policy, uint64_t seed, int env, int step, const BrefState* s, int* prev) {
    uint64_t r = par_key(seed, (uint64_t)env, (uint64_t)step);
    if (policy == PAR_POLICY_MIXED) {
        policy = env % 3;
    }
    int a;
    if (policy == PAR_POLICY_RANDOM) {
        a = (int)(r % 3u);
    } else if (policy == PAR_POLICY_STICKY) {
        a = (par_unit(r) < 0.8f && step > 0) ? *prev : (int)((r >> 32) % 3u);
    } else {
        a = par_tracker_action(s, r);
    }
    *prev = a;
    return a;
}

// Adversarial states for single-transition tests. Every case is a pure function of (seed, case index).
enum {
    PAR_EDGE_BRICK_CORNER = 0,   // ball corner at a brick corner, moving into it, offsets of 0 to a few px or ulps
    PAR_EDGE_WALLS = 1,          // side and back walls, both at once, and positions past the bounds
    PAR_EDGE_PADDLE = 2,         // paddle edges, centre (vx = 0), half width, speed-up on every 4th hit
    PAR_EDGE_LOSE_BALL = 3,      // ball lost in frame 1, 2 or 3 of the skip, with and without lives left
    PAR_EDGE_LAST_BRICK = 4,     // last brick of a board: half-max refill and the max-score terminal
    PAR_EDGE_RANDOM = 5,         // anything: random positions, velocities, masks and counters
    PAR_EDGE_KINDS = 6,
};

static const char* const PAR_EDGE_NAMES[PAR_EDGE_KINDS] = {
    "brick_corner", "walls", "paddle", "lose_ball", "last_brick", "random",
};

static inline float par_nudge(float x, int ulps) {
    for (int i = 0; i < ulps; i++) {
        x = nextafterf(x, INFINITY);
    }
    for (int i = 0; i > ulps; i--) {
        x = nextafterf(x, -INFINITY);
    }
    return x;
}

static inline float par_pick_offset(uint64_t r) {
    static const float px[8] = {0.0f, 0.0f, 0.5f, -0.5f, 1.0f, -1.0f, 3.0f, -3.0f};
    return px[r & 7u];
}

static inline void par_base_state(BrefState* s, uint64_t r) {
    static const float speeds[4] = {256.0f, 320.0f, 384.0f, 448.0f};
    memset(s, 0, sizeof(*s));
    s->paddle_width = (r & 1u) ? 31.0f : 62.0f;
    s->paddle_x = par_unit(par_mix(r ^ 1u)) * (576.0f - s->paddle_width);
    s->paddle_y = 312.0f;
    s->ball_speed = speeds[(r >> 1) & 3u];
    s->balls_fired = 1;
    s->hits = (int32_t)((r >> 3) & 7u);
    s->num_balls = (int32_t)((r >> 6) % 6u);
    s->score = (int32_t)((r >> 9) % 400u);
    s->tick = (int32_t)((r >> 18) % 3000u);
    s->rng = (uint32_t)(par_mix(r ^ 2u) | 1u);
    for (int w = 0; w < BREF_BRICK_WORDS; w++) {
        s->brick_mask[w] = (uint32_t)par_mix(r ^ (uint64_t)(10 + w)) & (uint32_t)par_mix(r ^ (uint64_t)(20 + w));
    }
    s->brick_mask[3] &= (1u << (108 - 96)) - 1u;
}

static inline void par_set_velocity(BrefState* s, float angle) {
    float speed_tick = s->ball_speed * (1.0f / 60.0f);
    s->ball_vx = sinf(angle) * speed_tick;
    s->ball_vy = cosf(angle) * speed_tick;
}

static inline int par_brick_points(int idx) {
    return 7 - 3 * ((idx / 18) / 2);
}

static inline void par_edge_state(int kind, uint64_t seed, int case_index, BrefState* s) {
    uint64_t r = par_key(seed, (uint64_t)(1000 + kind), (uint64_t)case_index);
    par_base_state(s, r);
    uint64_t q = par_mix(r ^ 0x51u);
    int ulps = (int)((q >> 20) % 5u) - 2;
    float angle = (par_unit(par_mix(q)) - 0.5f) * 3.0f;  // within about +-86 degrees of straight down
    if (kind == PAR_EDGE_BRICK_CORNER) {
        int brick = (int)((q >> 8) % 108u);
        s->brick_mask[brick >> 5] &= ~(1u << (brick & 31));
        float bx = (float)((brick % 18) * 32);
        float by = (float)((brick / 18) * 12 + 50);
        int corner = (int)((q >> 16) & 3u);  // which brick corner the ball corner meets
        float cx = bx + ((corner & 1) ? 32.0f : 0.0f);
        float cy = by + ((corner & 2) ? 12.0f : 0.0f);
        s->ball_x = par_nudge(cx - ((corner & 1) ? 0.0f : 32.0f) + par_pick_offset(q >> 24), ulps);
        s->ball_y = par_nudge(cy - ((corner & 2) ? 0.0f : 32.0f) + par_pick_offset(q >> 28), -ulps);
        par_set_velocity(s, angle);
        s->ball_vx = (corner & 1) ? -fabsf(s->ball_vx) : fabsf(s->ball_vx);
        s->ball_vy = (corner & 2) ? -fabsf(s->ball_vy) : fabsf(s->ball_vy);
        if ((q >> 32) & 1u) {  // arrive exactly at the corner halfway through the frame
            s->ball_x -= 0.5f * s->ball_vx;
            s->ball_y -= 0.5f * s->ball_vy;
        }
    } else if (kind == PAR_EDGE_WALLS) {
        static const float near_left[6] = {-3.0f, -0.5f, 0.0f, 0.25f, 1.0f, 4.0f};
        int side = (int)((q >> 8) % 3u);
        par_set_velocity(s, angle);
        s->ball_y = 60.0f + par_unit(par_mix(q ^ 3u)) * 200.0f;
        if (side == 0) {
            s->ball_x = par_nudge(near_left[(q >> 12) % 6u], ulps);
            s->ball_vx = -fabsf(s->ball_vx);
        } else if (side == 1) {
            s->ball_x = par_nudge(576.0f - 32.0f - near_left[(q >> 12) % 6u], ulps);
            s->ball_vx = fabsf(s->ball_vx);
        } else {  // top wall, sometimes in a top corner as well
            s->ball_y = par_nudge(near_left[(q >> 12) % 6u], ulps);
            s->ball_vy = -fabsf(s->ball_vy);
            s->ball_x = ((q >> 16) & 1u) ? par_nudge(near_left[(q >> 20) % 6u], -ulps)
                                         : par_unit(par_mix(q ^ 4u)) * 544.0f;
            if ((q >> 24) & 1u) {
                s->ball_vx = -fabsf(s->ball_vx);
            }
        }
    } else if (kind == PAR_EDGE_PADDLE) {
        par_set_velocity(s, angle);
        s->ball_vy = fabsf(s->ball_vy);
        static const float lead[5] = {0.0f, 0.5f, 1.0f, 2.0f, 6.0f};
        s->ball_y = par_nudge(312.0f - 32.0f - lead[(q >> 8) % 5u] * s->ball_vy, ulps);
        int where = (int)((q >> 12) % 4u);
        if (where == 0) {  // left edge of the paddle
            s->ball_x = par_nudge(s->paddle_x - 32.0f + par_pick_offset(q >> 16) * 0.5f, ulps);
        } else if (where == 1) {  // right edge
            s->ball_x = par_nudge(s->paddle_x + s->paddle_width + par_pick_offset(q >> 16) * 0.5f, ulps);
        } else if (where == 2) {  // centred, so the bounce is straight up
            s->ball_x = s->paddle_x + 0.5f * s->paddle_width - 16.0f;
            s->ball_vx = 0.0f;
        } else {
            s->ball_x = s->paddle_x - 32.0f + par_unit(par_mix(q ^ 5u)) * (s->paddle_width + 32.0f);
        }
        if ((q >> 20) & 1u) {
            s->paddle_x = ((q >> 21) & 1u) ? 0.0f : 576.0f - s->paddle_width;
        }
        if ((q >> 22) & 1u) {
            s->hits = 3;
        }
        if ((q >> 23) & 1u) {  // a paddle hit at exactly half the max score refills the board
            s->score = 432;
            s->brick_mask[0] = s->brick_mask[1] = s->brick_mask[2] = 0xffffffffu;
            s->brick_mask[3] = (1u << 12) - 1u;
        }
    } else if (kind == PAR_EDGE_LOSE_BALL) {
        par_set_velocity(s, angle);
        s->ball_vy = fabsf(s->ball_vy) + 0.1f;
        int frame = (int)((q >> 8) % 3u) + 1;  // the frame of the skip in which the ball crosses the line
        s->ball_y = par_nudge(320.0f - (float)frame * s->ball_vy + 0.01f, ulps);
        s->ball_x = ((q >> 10) & 1u) ? 0.0f : 544.0f;
        s->paddle_x = ((q >> 10) & 1u) ? 576.0f - s->paddle_width : 0.0f;
        s->num_balls = (int32_t)((q >> 12) % 2u);
    } else if (kind == PAR_EDGE_LAST_BRICK) {
        int brick = (int)((q >> 8) % 108u);
        for (int w = 0; w < BREF_BRICK_WORDS; w++) {
            s->brick_mask[w] = 0xffffffffu;
        }
        s->brick_mask[3] = (1u << 12) - 1u;
        s->brick_mask[brick >> 5] &= ~(1u << (brick & 31));
        s->score = ((q >> 16) & 1u) ? 864 - par_brick_points(brick) : 432 - par_brick_points(brick);
        float bx = (float)((brick % 18) * 32);
        float by = (float)((brick / 18) * 12 + 50);
        s->ball_x = bx + par_unit(par_mix(q ^ 6u)) * 20.0f - 10.0f;
        par_set_velocity(s, angle * 0.5f);
        s->ball_vy = -fabsf(s->ball_vy);
        s->ball_y = by + 12.0f + par_unit(par_mix(q ^ 7u)) * 2.0f * fabsf(s->ball_vy);
    } else {
        s->ball_x = par_unit(par_mix(q ^ 8u)) * 620.0f - 22.0f;
        s->ball_y = par_unit(par_mix(q ^ 9u)) * 340.0f - 5.0f;
        par_set_velocity(s, par_unit(par_mix(q ^ 10u)) * 6.2831853f);
        if (((q >> 8) & 7u) == 0u) {
            s->ball_vx = 0.0f;
        }
        if (((q >> 8) & 7u) == 1u) {
            s->ball_vy = 0.0f;
        }
        s->balls_fired = (int32_t)((q >> 12) & 1u);
        s->score = (int32_t)((q >> 13) % 865u);
    }
}

// Field-by-field comparison of two states.
typedef struct {
    const char* name;
    size_t offset;
    int is_float;
} ParField;

static const ParField PAR_FIELDS[] = {
    {"paddle_x", offsetof(BrefState, paddle_x), 1},
    {"paddle_y", offsetof(BrefState, paddle_y), 1},
    {"ball_x", offsetof(BrefState, ball_x), 1},
    {"ball_y", offsetof(BrefState, ball_y), 1},
    {"ball_vx", offsetof(BrefState, ball_vx), 1},
    {"ball_vy", offsetof(BrefState, ball_vy), 1},
    {"paddle_width", offsetof(BrefState, paddle_width), 1},
    {"ball_speed", offsetof(BrefState, ball_speed), 1},
    {"score", offsetof(BrefState, score), 0},
    {"balls_fired", offsetof(BrefState, balls_fired), 0},
    {"hits", offsetof(BrefState, hits), 0},
    {"num_balls", offsetof(BrefState, num_balls), 0},
    {"tick", offsetof(BrefState, tick), 0},
    {"rng", offsetof(BrefState, rng), 0},
    {"brick_mask0", offsetof(BrefState, brick_mask) + 0, 0},
    {"brick_mask1", offsetof(BrefState, brick_mask) + 4, 0},
    {"brick_mask2", offsetof(BrefState, brick_mask) + 8, 0},
    {"brick_mask3", offsetof(BrefState, brick_mask) + 12, 0},
};
#define PAR_NUM_FIELDS ((int)(sizeof(PAR_FIELDS) / sizeof(PAR_FIELDS[0])))

static inline int64_t par_ordered(float f) {
    int32_t i;
    memcpy(&i, &f, sizeof(i));
    return i >= 0 ? (int64_t)i : (int64_t)INT32_MIN - (int64_t)i;
}

// Distance in units in the last place; +0 and -0 are 1 apart, so bitwise equality is distance 0.
static inline int64_t par_ulp_distance(float a, float b) {
    int64_t d = par_ordered(a) - par_ordered(b);
    return d < 0 ? -d : d;
}

static inline uint32_t par_field_bits(const BrefState* s, int field) {
    uint32_t v;
    memcpy(&v, (const char*)s + PAR_FIELDS[field].offset, sizeof(v));
    return v;
}

static inline float par_field_float(const BrefState* s, int field) {
    float v;
    memcpy(&v, (const char*)s + PAR_FIELDS[field].offset, sizeof(v));
    return v;
}
