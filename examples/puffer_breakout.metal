// @mp_env name=puffer_breakout obs_dim=118 action_type=discrete action_dim=3 state_bytes=80 metrics=perf,frames
//
// PufferLib 5.0's CUDA Breakout (ocean/breakout/breakout.cu at commit 64e45702080a4fd60873ba0fbd0de6f08a16520b),
// ported to a MetalPuffer GPU env plugin. Copyright (c) 2022 PufferAI, MIT License; the license text is in
// bench/cross-platform/reference/pufferlib/LICENSE. MetalPuffer's own Breakout (workload C) is a different env.
//
// Behavior follows the CUDA source, not PufferLib's CPU breakout.h, which differs (see
// bench/cross-platform/compatibility.md):
//   - config/breakout.ini [env]: 576x330 screen, 6x18 bricks of 32x12, 62x8 paddle, 32x32 ball,
//     ball speed 256 rising to 448 px/s, paddle 620 px/s, frameskip 3, discrete actions NOOP/LEFT/RIGHT
//   - each env's coin flip at ball launch comes from xorshift32 seeded with env index + 1, whatever the run's seed
//   - a terminal inside the frameskip loop resets the env and the remaining frames run on the new episode
//   - observations are rounded to bf16, as the CUDA env stores them. MetalPuffer's default fp16 observation
//     buffer holds those values exactly except below fp16's normal range (|x| < 2^-14, such as vx/512 of a
//     nearly vertical ball), where it rounds them by less than 3e-8. --fp32 (which makes the whole network
//     fp32) stores them all exactly
//   - observations 8 (balls left) and 9 (paddle width) are always 0: the CUDA kernels write the 10 scalar
//     features with 8 lanes per env, so those two are never written into the zeroed buffer
//
// Episode stats: return = score; length = agent steps; metrics perf = score / 864 and frames = ticks (the
// length PufferLib logs as episode_length).
//
// Train: ./metalpuffer --env-metal examples/puffer_breakout.metal --num-envs 4096 --bptt 32 ...

#define PB_WIDTH 576
#define PB_HEIGHT 330
#define PB_PADDLE_WIDTH 62.0f
#define PB_PADDLE_HEIGHT 8.0f
#define PB_BALL_WIDTH 32
#define PB_BALL_HEIGHT 32
#define PB_BRICK_WIDTH 32
#define PB_BRICK_HEIGHT 12
#define PB_BRICK_ROWS 6
#define PB_BRICK_COLS 18
#define PB_NUM_BRICKS 108
#define PB_INITIAL_BALL_SPEED 256.0f
#define PB_MAX_BALL_SPEED 448.0f
#define PB_PADDLE_SPEED 620.0f
#define PB_FRAMESKIP 3
#define PB_HALF_MAX_SCORE 432
#define PB_MAX_SCORE 864

#define PB_OBS_SIZE 118
#define PB_HALF_PADDLE_WIDTH 31
#define PB_Y_OFFSET 50
#define PB_TICK_RATE (1.0f / 60.0f)
#define PB_LEFT 1
#define PB_RIGHT 2
#define PB_BRICK_INDEX_NO_COLLISION -4
#define PB_BRICK_INDEX_SIDEWALL_COLLISION -3
#define PB_BRICK_INDEX_BACKWALL_COLLISION -2
#define PB_BRICK_INDEX_PADDLE_COLLISION -1
#define PB_BRICK_WORDS 4
#define PB_PI 3.14159265358979323846f

struct PufBreakoutState {
    float    paddle_x;
    float    paddle_y;
    float    ball_x;
    float    ball_y;
    float    ball_vx;
    float    ball_vy;
    float    paddle_width;
    float    ball_speed;
    int32_t  score;
    int32_t  balls_fired;
    int32_t  hits;
    int32_t  num_balls;
    int32_t  tick;
    uint32_t rng;
    uint32_t brick_mask[PB_BRICK_WORDS];  // bit set = destroyed
    uint32_t agent_steps;                 // decisions in the current episode (episode length for MetalPuffer)
    uint32_t pad0;                        // 80 bytes
};

struct PbCollisionInfo {
    float t;
    float overlap;
    float x;
    float y;
    float vx;
    float vy;
    int   brick_index;
};

static inline bool pb_brick_alive(thread const PufBreakoutState& s, int i) {
    return (s.brick_mask[i >> 5] & (1u << (i & 31))) == 0u;
}

static inline void pb_brick_destroy(thread PufBreakoutState& s, int i) {
    s.brick_mask[i >> 5] |= (1u << (i & 31));
}

static inline void pb_brick_clear_all(thread PufBreakoutState& s) {
    for (int w = 0; w < PB_BRICK_WORDS; w++) {
        s.brick_mask[w] = 0u;
    }
}

// breakout.cu:147
static inline uint32_t pb_xorshift(thread uint32_t& seed) {
    uint32_t x = seed;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    seed = x ? x : 0xA341316Cu;
    return seed;
}

// __float2bfloat16: round to nearest, ties to even, kept in a float. No NaN reaches it.
static inline float pb_bf16(float v) {
    uint32_t u = as_type<uint32_t>(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xffff0000u);
}

// breakout.cu:192 with its 8 lanes: scalars 0-7, never 8 and 9, then every brick.
static inline void pb_write_obs(thread const PufBreakoutState& s, device mp_obs_t* obs, uint32_t tid,
                                constant EnvKernelParams& p) {
    mp_write_obs(obs, tid, p, 0u, pb_bf16(s.paddle_x / (float)PB_WIDTH));
    mp_write_obs(obs, tid, p, 1u, pb_bf16(s.paddle_y / (float)PB_HEIGHT));
    mp_write_obs(obs, tid, p, 2u, pb_bf16(s.ball_x / (float)PB_WIDTH));
    mp_write_obs(obs, tid, p, 3u, pb_bf16(s.ball_y / (float)PB_HEIGHT));
    mp_write_obs(obs, tid, p, 4u, pb_bf16(s.ball_vx / 512.0f));
    mp_write_obs(obs, tid, p, 5u, pb_bf16(s.ball_vy / 512.0f));
    mp_write_obs(obs, tid, p, 6u, pb_bf16(s.balls_fired / 5.0f));
    mp_write_obs(obs, tid, p, 7u, pb_bf16(s.score / 864.0f));
    mp_write_obs(obs, tid, p, 8u, 0.0f);
    mp_write_obs(obs, tid, p, 9u, 0.0f);
    for (int i = 0; i < PB_NUM_BRICKS; i++) {
        mp_write_obs(obs, tid, p, 10u + (uint32_t)i, pb_brick_alive(s, i) ? 0.0f : 1.0f);
    }
    mp_zero_obs_pad(obs, tid, p);
}

// GPU contact angles have |x| < pi/4 + (16 + 448/60)*pi/(2*31) < 2.
// Match the pinned macOS reference with range reduction and compensated
// Horner evaluation. Each pair holds a high value and its low residual.
// The coefficients fit the host sine/cosine rounding intervals, independently
// of all game inputs. bench/learning/check_math.py verifies the entire range.
static inline float2 pb_sum(float a, float b) {
    float s = a + b;
    return float2(s, b - (s - a));
}
static inline float2 pb_mul(float2 a, float2 b) {
    float p = a.x * b.x;
    return pb_sum(p, fma(a.x, b.x, -p) + (a.x * b.y + a.y * b.x));
}
static inline float2 pb_horner(float2 z, float2 p, float2 c) {
    float2 q = pb_mul(z, p);
    float2 s = pb_sum(c.x, q.x);
    return pb_sum(s.x, s.y + (q.y + c.y));
}
// Suppress double rounding of an exact residual near a halfway case.
static inline float pb_finish(float hi, float mid, float lo) {
    float2 e = pb_sum(mid, lo);
    uint bits = as_type<uint>(e.x);
    if ((bits & 0x7fffffu) == 0u && e.y != 0.0f)
        bits += (e.x * e.y > 0.0f) ? 1u : 0xffffffffu;
    return hi + as_type<float>(bits);
}
static inline float2 pb_sincos(float x) {
    float a = abs(x);
    if (a < 0x1p-13f) return float2(x, 1.0f);
    bool swap = a > 0x1.921fb6p-1f;
    float2 r = swap ? pb_sum(0x1.921fb6p+0f - a, -4.371138828673793e-8f) : float2(a, 0.0f);
    if (swap) r = pb_sum(r.x, r.y - 1.715124499442883e-15f);
    float2 z = pb_mul(r, r);
    // sin(r) = r + r^3 P(r²), cos(r) = 1 + r² Q(r²).
    float2 s = float2(-1.9515283930e-04f, 6.4048545113e-12f);
    s = pb_horner(z, s, float2(8.3321603015e-03f, 4.6097298201e-10f));
    s = pb_horner(z, s, float2(-1.6666655242e-01f, 6.3288796426e-09f));
    float2 c = float2(2.4383558412e-05f, -1.2473146973e-13f);
    c = pb_horner(z, c, float2(-1.3886681991e-03f, 4.4973240410e-11f));
    c = pb_horner(z, c, float2(4.1666619480e-02f, 8.7369361745e-10f));
    c = pb_horner(z, c, float2(-5.0000000000e-01f, 3.0555897812e-09f));
    float2 ds = pb_mul(pb_mul(r, z), s);
    float2 dc = pb_mul(z, c);
    float2 fs = pb_sum(r.x, ds.x);
    float2 fc = pb_sum(1.0f, dc.x);
    float sv = pb_finish(fs.x, fs.y, ds.y + r.y);
    float cv = pb_finish(fc.x, fc.y, dc.y);
    return float2(copysign(swap ? cv : sv, x), swap ? sv : cv);
}

// Metal flushes binary32 subnormals. A strictly negative coordinate still
// triggers boundary repair. A tiny positive distance to the wall can give a
// positive time of impact. Recover its rounded mantissa in units of 2^-149.
// Contact order compares the unsigned bits of positive times (monotone).
static inline bool pb_negative(float x) {
    return as_type<uint>(x) > 0x80000000u;
}
static inline float pb_time(float wall, float x, float velocity) {
    uint u = as_type<uint>(x);
    if (wall == 0.0f && u > 0u && u < 0x00800000u && velocity < 0.0f) {
        float scaled = float(u) / (-velocity);
        if (scaled < 0x1p23f) return as_type<float>(uint(rint(scaled)));
        return scaled * 0x1p-126f * 0x1p-23f;
    }
    return (wall - x) / velocity;
}
static inline bool pb_before(float t, float best, float overlap, float saved) {
    uint a = as_type<uint>(t), b = as_type<uint>(best);
    return a > 0u && a <= as_type<uint>(1.0f) && (a < b || (a == b && overlap > saved));
}

// breakout.cu:219
static inline bool pb_calc_vline_collision(float xw, float yw, float hw, float x, float y, float vx, float vy,
                                           float h, thread PbCollisionInfo& col) {
    float t_new = pb_time(xw, x, vx);
    float topmost = fmin(yw + hw, y + h + vy * t_new);
    float botmost = fmax(yw, y + vy * t_new);
    float overlap_new = topmost - botmost;

    if (overlap_new > 0.0f && pb_before(t_new, col.t, overlap_new, col.overlap)) {
        col.t = t_new;
        col.overlap = overlap_new;
        col.x = xw;
        col.y = y + vy * t_new;
        col.vx = -vx;
        col.vy = vy;
        return true;
    }
    return false;
}

// breakout.cu:239
static inline bool pb_calc_hline_collision(float xw, float yw, float ww, float x, float y, float vx, float vy,
                                           float w, thread PbCollisionInfo& col) {
    float t_new = pb_time(yw, y, vy);
    float rightmost = fmin(xw + ww, x + w + vx * t_new);
    float leftmost = fmax(xw, x + vx * t_new);
    float overlap_new = rightmost - leftmost;

    if (overlap_new > 0.0f && pb_before(t_new, col.t, overlap_new, col.overlap)) {
        col.t = t_new;
        col.overlap = overlap_new;
        col.x = x + vx * t_new;
        col.y = yw;
        col.vx = vx;
        col.vy = -vy;
        return true;
    }
    return false;
}

// breakout.cu:259
static inline void pb_calc_brick_collision(float brick_x, float brick_y, float bw, float bh, float ball_x,
                                           float ball_y, float ball_vx, float ball_vy, float ball_w, float ball_h,
                                           int idx, thread PbCollisionInfo& collision_info) {
    bool collision = false;

    if (ball_vx > 0.0f) {
        if (pb_calc_vline_collision(brick_x, brick_y, bh, ball_x + ball_w, ball_y, ball_vx, ball_vy, ball_h,
                                    collision_info)) {
            collision = true;
            collision_info.x -= ball_w;
        }
    } else if (ball_vx < 0.0f) {
        if (pb_calc_vline_collision(brick_x + bw, brick_y, bh, ball_x, ball_y, ball_vx, ball_vy, ball_h,
                                    collision_info)) {
            collision = true;
        }
    }

    if (ball_vy > 0.0f) {
        if (pb_calc_hline_collision(brick_x, brick_y, bw, ball_x, ball_y + ball_h, ball_vx, ball_vy, ball_w,
                                    collision_info)) {
            collision = true;
            collision_info.y -= ball_h;
        }
    } else if (ball_vy < 0.0f) {
        if (pb_calc_hline_collision(brick_x, brick_y + bh, bw, ball_x, ball_y, ball_vx, ball_vy, ball_w,
                                    collision_info)) {
            collision = true;
        }
    }
    if (collision) {
        collision_info.brick_index = idx;
    }
}

// breakout.cu:296
static inline void pb_calc_all_brick_collisions(thread PufBreakoutState& s, thread PbCollisionInfo& collision_info) {
    float ball_x = s.ball_x;
    float ball_vx = s.ball_vx;
    float ball_y = s.ball_y;
    float ball_vy = s.ball_vy;
    float ball_w = (float)PB_BALL_WIDTH;
    float ball_h = (float)PB_BALL_HEIGHT;
    float ball_x_dst = ball_x + ball_vx;
    float ball_y_dst = ball_y + ball_vy;
    int bw = PB_BRICK_WIDTH;
    int bh = PB_BRICK_HEIGHT;
    int rows = PB_BRICK_ROWS;
    int cols = PB_BRICK_COLS;

    float brick_bottom = (float)(PB_Y_OFFSET + rows * bh);
    float ball_top = fmin(ball_y, ball_y_dst);
    if (ball_top >= brick_bottom) {
        return;
    }

    int row_from = (int)((fmin(ball_y, ball_y_dst) - PB_Y_OFFSET) / (float)bh);
    if (row_from < 0) row_from = 0;
    if (row_from >= rows) return;

    int column_from = (int)(fmin(ball_x, ball_x_dst) / (float)bw);
    if (column_from < 0) column_from = 0;

    float ball_x_end = ball_x + ball_w;
    float ball_x_dst_end = ball_x_dst + ball_w;
    int column_to = (int)(fmax(ball_x_end, ball_x_dst_end) / (float)bw);
    if (column_to >= cols) column_to = cols - 1;

    float ball_y_end = ball_y + ball_h;
    float ball_y_dst_end = ball_y_dst + ball_h;
    int row_to = (int)((fmax(ball_y_end, ball_y_dst_end) - PB_Y_OFFSET) / (float)bh);
    if (row_to >= rows) row_to = rows - 1;

    float bwf = (float)bw;
    float bhf = (float)bh;

    for (int row = row_from; row <= row_to; row++) {
        float brick_y = (float)(row * bh + PB_Y_OFFSET);
        int row_base = row * cols;
        for (int column = column_from; column <= column_to; column++) {
            int brick_index = row_base + column;
            if (pb_brick_alive(s, brick_index)) {
                float brick_x = (float)(column * bw);
                pb_calc_brick_collision(brick_x, brick_y, bwf, bhf, ball_x, ball_y, ball_vx, ball_vy, ball_w,
                                        ball_h, brick_index, collision_info);
            }
        }
    }
}

// breakout.cu:356
static inline bool pb_calc_paddle_ball_collisions(thread PufBreakoutState& s, thread PbCollisionInfo& collision_info) {
    float base_angle = PB_PI / 4.0f;
    float ball_h = (float)PB_BALL_HEIGHT;
    float ball_w = (float)PB_BALL_WIDTH;

    if (s.ball_y + ball_h + s.ball_vy < s.paddle_y) {
        return false;
    }

    if (!pb_calc_hline_collision(s.paddle_x, s.paddle_y, s.paddle_width, s.ball_x, s.ball_y + ball_h, s.ball_vx,
                                 s.ball_vy, ball_w, collision_info) || collision_info.t > 1.0f) {
        return false;
    }

    collision_info.y -= ball_h;
    collision_info.brick_index = PB_BRICK_INDEX_PADDLE_COLLISION;

    float relative_intersection = ((s.ball_x + ball_w * 0.5f) - s.paddle_x) / s.paddle_width;
    float angle = -base_angle + relative_intersection * 2.0f * base_angle;
    float speed_tick = s.ball_speed * PB_TICK_RATE;
    float2 sc = pb_sincos(angle);
    s.ball_vx = sc.x * speed_tick;
    s.ball_vy = -sc.y * speed_tick;
    s.hits += 1;
    if (s.hits % 4 == 0 && s.ball_speed < PB_MAX_BALL_SPEED) {
        s.ball_speed += 64;
    }
    if (s.score == PB_HALF_MAX_SCORE) {
        pb_brick_clear_all(s);
    }
    return true;
}

// breakout.cu:392
static inline void pb_calc_all_wall_collisions(thread PufBreakoutState& s, thread PbCollisionInfo& collision_info) {
    float ball_x = s.ball_x;
    float ball_y = s.ball_y;
    float ball_vx = s.ball_vx;
    float ball_vy = s.ball_vy;
    float ball_w = (float)PB_BALL_WIDTH;
    float ball_h = (float)PB_BALL_HEIGHT;
    float width = (float)PB_WIDTH;
    float height = (float)PB_HEIGHT;

    if (ball_vx < 0.0f) {
        if (pb_calc_vline_collision(0.0f, 0.0f, height, ball_x, ball_y, ball_vx, ball_vy, ball_h, collision_info)) {
            collision_info.brick_index = PB_BRICK_INDEX_SIDEWALL_COLLISION;
        }
    } else if (ball_vx > 0.0f) {
        if (pb_calc_vline_collision(width, 0.0f, height, ball_x + ball_w, ball_y, ball_vx, ball_vy, ball_h,
                                    collision_info)) {
            collision_info.x -= ball_w;
            collision_info.brick_index = PB_BRICK_INDEX_SIDEWALL_COLLISION;
        }
    }
    if (ball_vy < 0.0f) {
        if (pb_calc_hline_collision(0.0f, 0.0f, width, ball_x, ball_y, ball_vx, ball_vy, ball_w, collision_info)) {
            collision_info.brick_index = PB_BRICK_INDEX_BACKWALL_COLLISION;
        }
    }
}

// breakout.cu:424
static inline void pb_check_wall_bounds(thread PufBreakoutState& s) {
    float offset = PB_MAX_BALL_SPEED * 1.1f * PB_TICK_RATE;
    float width = (float)PB_WIDTH;
    if (pb_negative(s.ball_x)) {
        s.ball_x += offset;
    }
    if (s.ball_x > width) {
        s.ball_x -= offset;
    }
    if (pb_negative(s.ball_y)) {
        s.ball_y += offset;
    }
}

// breakout.cu:438
static inline void pb_destroy_brick(thread PufBreakoutState& s, int brick_idx, thread float& reward) {
    float gained_points = 7 - 3 * ((brick_idx / PB_BRICK_COLS) / 2);

    s.score += (int)gained_points;
    pb_brick_destroy(s, brick_idx);
    reward += gained_points;

    if (brick_idx / PB_BRICK_COLS < 3) {
        s.ball_speed = PB_MAX_BALL_SPEED;
    }
}

// breakout.cu:452
static inline bool pb_handle_collisions(thread PufBreakoutState& s, thread float& reward) {
    PbCollisionInfo collision_info = {2.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, PB_BRICK_INDEX_NO_COLLISION};

    pb_check_wall_bounds(s);

    pb_calc_all_brick_collisions(s, collision_info);
    pb_calc_all_wall_collisions(s, collision_info);
    pb_calc_paddle_ball_collisions(s, collision_info);
    if (collision_info.brick_index != PB_BRICK_INDEX_PADDLE_COLLISION && collision_info.t <= 1.0f) {
        s.ball_x = collision_info.x;
        s.ball_y = collision_info.y;
        s.ball_vx = collision_info.vx;
        s.ball_vy = collision_info.vy;
        if (collision_info.brick_index >= 0) {
            pb_destroy_brick(s, collision_info.brick_index, reward);
        }
        if (collision_info.brick_index == PB_BRICK_INDEX_BACKWALL_COLLISION) {
            s.paddle_width = PB_HALF_PADDLE_WIDTH;
        }
    }
    return collision_info.brick_index != PB_BRICK_INDEX_NO_COLLISION;
}

// breakout.cu:483
static inline void pb_reset_round(thread PufBreakoutState& s) {
    s.balls_fired = 0;
    s.hits = 0;
    s.ball_speed = PB_INITIAL_BALL_SPEED;
    s.paddle_width = PB_PADDLE_WIDTH;

    s.paddle_x = PB_WIDTH / 2.0f - s.paddle_width / 2.0f;
    s.paddle_y = PB_HEIGHT - PB_PADDLE_HEIGHT - 10;

    s.ball_x = s.paddle_x + (s.paddle_width / 2.0f - PB_BALL_WIDTH / 2.0f);
    s.ball_y = PB_HEIGHT / 2.0f - 30;

    s.ball_vx = 0.0f;
    s.ball_vy = 0.0f;
}

// breakout.cu:500
static inline void pb_reset_state(thread PufBreakoutState& s) {
    s.score = 0;
    s.num_balls = 5;
    pb_brick_clear_all(s);
    pb_reset_round(s);
    s.tick = 0;
}

// Upstream's add_log, as MetalPuffer records an episode: return = score, length = decisions.
static inline void pb_record_episode(device EpisodeStatsBuf* stats, thread const PufBreakoutState& s) {
    gpu_record_episode_m(stats, (float)s.score, (float)s.agent_steps, s.score / (float)PB_MAX_SCORE, (float)s.tick,
                         0.0f, 0.0f);
}

// breakout.cu:508
static inline void pb_step_frame(thread PufBreakoutState& s, float action, thread float& reward,
                                 thread float& terminal, device EpisodeStatsBuf* stats) {
    float act = 0.0f;
    if (s.balls_fired == 0) {
        s.balls_fired = 1;
        float speed_tick = s.ball_speed * PB_TICK_RATE;

        // cosf and sinf of PB_PI / 3.25f rounded by the host compiler.
        s.ball_vy = as_type<float>(1058106544u) * speed_tick;
        s.ball_vx = as_type<float>(1062383378u) * speed_tick;
        if ((pb_xorshift(s.rng) & 1u) == 0u) {
            s.ball_vx = -s.ball_vx;
        }
    } else if (action == PB_LEFT) {
        act = -1.0f;
    } else if (action == PB_RIGHT) {
        act = 1.0f;
    }
    s.paddle_x = fmin((float)PB_WIDTH - s.paddle_width, fmax(0.0f, s.paddle_x + act * PB_PADDLE_SPEED * PB_TICK_RATE));

    if (!pb_handle_collisions(s, reward)) {
        s.ball_x += s.ball_vx;
        s.ball_y += s.ball_vy;
    }

    if (s.ball_y >= s.paddle_y + PB_PADDLE_HEIGHT) {
        s.num_balls -= 1;
        pb_reset_round(s);
    }
    if (s.num_balls < 0 || s.score == PB_MAX_SCORE) {
        terminal = 1.0f;
        pb_record_episode(stats, s);
        s.agent_steps = 0u;
        pb_reset_state(s);
    }
}

// Upstream's puf_vec_create plus puf_reset: rng = env index + 1, then a fresh episode.
kernel void mp_env_init(
    device PufBreakoutState*  states [[buffer(0)]],
    device mp_obs_t*          obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    PufBreakoutState s;
    s.rng = tid + 1u;
    s.hits = 0;
    s.balls_fired = 0;
    s.agent_steps = 0u;
    s.pad0 = 0u;
    pb_reset_state(s);
    pb_write_obs(s, obs, tid, p);
    states[tid] = s;
}

// breakout.cu:572, one thread per env.
kernel void mp_env_step(
    device PufBreakoutState*  states   [[buffer(0)]],
    device const int32_t*     actions  [[buffer(1)]],
    device mp_obs_t*          obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    PufBreakoutState s = states[tid];
    float reward = 0.0f;
    float terminal = 0.0f;
    float action = (float)actions[tid];
    s.agent_steps += 1u;
    for (int i = 0; i < PB_FRAMESKIP; i++) {
        s.tick += 1;
        pb_step_frame(s, action, reward, terminal, stats);
    }
    rew_out[tid] = reward;
    done_out[tid] = terminal;
    pb_write_obs(s, obs_out, tid, p);
    states[tid] = s;
}
