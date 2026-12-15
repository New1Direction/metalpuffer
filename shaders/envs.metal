#include "common.h"

// ============================================================================
// Utility: Device Copy (for rotating obs[T] -> obs[0] and dones[T] -> dones[0])
// ============================================================================
kernel void copy_f32(
    device const float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint32_t&  count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < count) {
        dst[tid] = src[tid];
    }
}

kernel void copy_f16(
    device const half* src [[buffer(0)]],
    device half*       dst [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < count) {
        dst[tid] = src[tid];
    }
}

static inline void gpu_record_episode(device EpisodeStatsBuf* stats, float ep_ret, float ep_len) {
    if (stats) {
        uint32_t slot = atomic_fetch_add_explicit(&stats->write_idx, 1u, memory_order_relaxed) & STATS_RING_MASK;
        stats->returns[slot] = ep_ret;
        stats->lengths[slot] = ep_len;
    }
}

static inline void gpu_record_episode_m(device EpisodeStatsBuf* stats, float ep_ret, float ep_len,
                                        float m0, float m1, float m2, float m3) {
    if (stats) {
        uint32_t slot = atomic_fetch_add_explicit(&stats->write_idx, 1u, memory_order_relaxed) & STATS_RING_MASK;
        stats->returns[slot]    = ep_ret;
        stats->lengths[slot]    = ep_len;
        stats->metrics[0][slot] = m0;
        stats->metrics[1][slot] = m1;
        stats->metrics[2][slot] = m2;
        stats->metrics[3][slot] = m3;
    }
}

// ============================================================================
// Environment 0: SQUARED (11x11 grid, perimeter target)
// ============================================================================
static inline void gpu_squared_write_obs(thread const SquaredState* s, device float* obs) {
    obs[0]  = ((float)s->ax * 0.1f) * 2.0f - 1.0f;
    obs[1]  = ((float)s->ay * 0.1f) * 2.0f - 1.0f;
    obs[2]  = ((float)s->tx * 0.1f) * 2.0f - 1.0f;
    obs[3]  = ((float)s->ty * 0.1f) * 2.0f - 1.0f;
    obs[4]  = (float)(s->tx - s->ax) * 0.1f;
    obs[5]  = (float)(s->ty - s->ay) * 0.1f;
    obs[6]  = (s->tx > s->ax) ? 1.0f : 0.0f;
    obs[7]  = (s->tx < s->ax) ? 1.0f : 0.0f;
    obs[8]  = (s->ty > s->ay) ? 1.0f : 0.0f;
    obs[9]  = (s->ty < s->ay) ? 1.0f : 0.0f;
    obs[10] = (float)s->step * (1.0f / (float)SQUARED_MAX_STEP);
    int32_t dx = s->tx - s->ax;
    if (dx < 0) dx = -dx;
    int32_t dy = s->ty - s->ay;
    if (dy < 0) dy = -dy;
    obs[11] = (float)(dx + dy) * 0.05f;
    obs[12] = (s->ay == 0) ? 1.0f : 0.0f;
    obs[13] = (s->ay == (SQUARED_GRID - 1)) ? 1.0f : 0.0f;
    obs[14] = (s->ax == 0) ? 1.0f : 0.0f;
    obs[15] = (s->ax == (SQUARED_GRID - 1)) ? 1.0f : 0.0f;
}

static inline void gpu_squared_reset(thread SquaredState* s) {
    s->ax = 5;
    s->ay = 5;
    uint32_t p = pcg32_bounded(&s->rng, 40u);
    if (p <= 10u) {
        s->tx = (int32_t)p;
        s->ty = 0;
    } else if (p <= 20u) {
        s->tx = 10;
        s->ty = (int32_t)(p - 10u);
    } else if (p <= 30u) {
        s->tx = (int32_t)(30u - p);
        s->ty = 10;
    } else {
        s->tx = 0;
        s->ty = (int32_t)(40u - p);
    }
    s->step = 0u;
    s->ep_return = 0.0f;
}

kernel void env_squared_init(
    device SquaredState*      states [[buffer(0)]],
    device float*             obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    SquaredState s;
    pcg32_seed(&s.rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 1ULL);
    gpu_squared_reset(&s);
    gpu_squared_write_obs(&s, obs + (size_t)tid * SQUARED_OBS_DIM);
    states[tid] = s;
}

kernel void env_squared_step(
    device SquaredState*      states   [[buffer(0)]],
    device const int32_t*     actions  [[buffer(1)]],
    device float*             obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    SquaredState s = states[tid];
    int32_t action = actions[tid];

    if (action == 0 && s.ay > 0) s.ay -= 1;
    else if (action == 1 && s.ay < (SQUARED_GRID - 1)) s.ay += 1;
    else if (action == 2 && s.ax > 0) s.ax -= 1;
    else if (action == 3 && s.ax < (SQUARED_GRID - 1)) s.ax += 1;

    s.step += 1u;
    float rew = -0.01f;
    uint8_t term = 0u;
    uint8_t trunc = 0u;

    if (s.ax == s.tx && s.ay == s.ty) {
        rew += 1.0f;
        term = 1u;
    } else if (s.step >= SQUARED_MAX_STEP) {
        trunc = 1u;
    }

    s.ep_return += rew;
    rew_out[tid] = rew;
    uint8_t done = (uint8_t)(term | trunc);
    done_out[tid] = done ? 1.0f : 0.0f;

    if (done) {
        gpu_record_episode(stats, s.ep_return, (float)s.step);
        gpu_squared_reset(&s);
    }
    gpu_squared_write_obs(&s, obs_out + (size_t)tid * SQUARED_OBS_DIM);
    states[tid] = s;
}

// ============================================================================
// Environment 1: SNAKE (12x12 grid, 3-ch grid + dir + compact relative features)
// ============================================================================
static inline void gpu_snake_spawn_food(device SnakeState* s, thread Pcg32* rng) {
    uint32_t empty = (uint32_t)SNAKE_CELLS - (uint32_t)s->length;
    if (empty == 0u) return;
    uint32_t k = pcg32_bounded(rng, empty);
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < (uint32_t)SNAKE_CELLS; ++i) {
        if (s->grid[i] == 0u) {
            if (cnt == k) {
                s->food_x = (uint8_t)(i % (uint32_t)SNAKE_GRID);
                s->food_y = (uint8_t)(i / (uint32_t)SNAKE_GRID);
                s->grid[i] = 3u;
                return;
            }
            cnt++;
        }
    }
}

static inline void gpu_snake_write_obs(device const SnakeState* s, device float* obs) {
    device float4* obs4 = (device float4*)obs;
    for (uint32_t i = 0u; i < 36u; ++i) {
        uint32_t base = i * 4u;
        uint8_t c0 = s->grid[base + 0u];
        uint8_t c1 = s->grid[base + 1u];
        uint8_t c2 = s->grid[base + 2u];
        uint8_t c3 = s->grid[base + 3u];
        obs4[i]        = float4(c0 == 2u ? 1.0f : 0.0f, c1 == 2u ? 1.0f : 0.0f, c2 == 2u ? 1.0f : 0.0f, c3 == 2u ? 1.0f : 0.0f);
        obs4[36u + i]  = float4(c0 == 1u ? 1.0f : 0.0f, c1 == 1u ? 1.0f : 0.0f, c2 == 1u ? 1.0f : 0.0f, c3 == 1u ? 1.0f : 0.0f);
        obs4[72u + i]  = float4(c0 == 3u ? 1.0f : 0.0f, c1 == 3u ? 1.0f : 0.0f, c2 == 3u ? 1.0f : 0.0f, c3 == 3u ? 1.0f : 0.0f);
    }
    uint8_t dir = s->dir;
    obs[432] = (dir == 0u) ? 1.0f : 0.0f;
    obs[433] = (dir == 1u) ? 1.0f : 0.0f;
    obs[434] = (dir == 2u) ? 1.0f : 0.0f;
    obs[435] = (dir == 3u) ? 1.0f : 0.0f;

    uint16_t hidx = s->head_idx;
    int32_t hx = (int32_t)s->body_x[hidx];
    int32_t hy = (int32_t)s->body_y[hidx];
    int32_t fx = (int32_t)s->food_x;
    int32_t fy = (int32_t)s->food_y;

    obs[436] = (float)(fx - hx) * (1.0f / (float)SNAKE_GRID);
    obs[437] = (float)(fy - hy) * (1.0f / (float)SNAKE_GRID);
    obs[438] = (fy < hy) ? 1.0f : 0.0f;
    obs[439] = (fy > hy) ? 1.0f : 0.0f;
    obs[440] = (fx < hx) ? 1.0f : 0.0f;
    obs[441] = (fx > hx) ? 1.0f : 0.0f;

    uint8_t up_occ = (hy == 0) ? 1u : s->grid[(hy - 1) * SNAKE_GRID + hx];
    uint8_t dn_occ = (hy == (SNAKE_GRID - 1)) ? 1u : s->grid[(hy + 1) * SNAKE_GRID + hx];
    uint8_t lf_occ = (hx == 0) ? 1u : s->grid[hy * SNAKE_GRID + (hx - 1)];
    uint8_t rt_occ = (hx == (SNAKE_GRID - 1)) ? 1u : s->grid[hy * SNAKE_GRID + (hx + 1)];

    obs[442] = (up_occ == 1u || up_occ == 2u) ? 1.0f : 0.0f;
    obs[443] = (dn_occ == 1u || dn_occ == 2u) ? 1.0f : 0.0f;
    obs[444] = (lf_occ == 1u || lf_occ == 2u) ? 1.0f : 0.0f;
    obs[445] = (rt_occ == 1u || rt_occ == 2u) ? 1.0f : 0.0f;
    obs[446] = (float)s->length * (1.0f / (float)SNAKE_CELLS);
    obs[447] = (float)s->steps_since_food * (1.0f / (float)SNAKE_STARVE);
}

static inline void gpu_snake_reset(device SnakeState* s, thread Pcg32* rng) {
    for (uint32_t i = 0u; i < (uint32_t)SNAKE_CELLS; ++i) {
        s->grid[i] = 0u;
    }
    s->body_x[0] = 4u; s->body_y[0] = 6u;
    s->body_x[1] = 5u; s->body_y[1] = 6u;
    s->body_x[2] = 6u; s->body_y[2] = 6u;
    s->head_idx = 2u;
    s->length = 3u;
    s->dir = 3u;
    s->grid[6u * SNAKE_GRID + 4u] = 1u;
    s->grid[6u * SNAKE_GRID + 5u] = 1u;
    s->grid[6u * SNAKE_GRID + 6u] = 2u;
    s->steps_since_food = 0u;
    s->ep_len = 0u;
    s->ep_return = 0.0f;
    gpu_snake_spawn_food(s, rng);
}

kernel void env_snake_init(
    device SnakeState*        states [[buffer(0)]],
    device float*             obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    device SnakeState* s = &states[tid];
    Pcg32 rng;
    pcg32_seed(&rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 1ULL);
    gpu_snake_reset(s, &rng);
    s->rng = rng;
    gpu_snake_write_obs(s, obs + (size_t)tid * SNAKE_OBS_DIM);
}

kernel void env_snake_step(
    device SnakeState*        states   [[buffer(0)]],
    device const int32_t*     actions  [[buffer(1)]],
    device float*             obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    device SnakeState* s = &states[tid];
    Pcg32 rng = s->rng;
    uint8_t act = (uint8_t)(actions[tid] & 3);
    uint8_t dir = s->dir;
    if ((act ^ dir) != 1u) {
        dir = act;
        s->dir = dir;
    }

    uint16_t hidx = s->head_idx;
    int32_t hx = (int32_t)s->body_x[hidx];
    int32_t hy = (int32_t)s->body_y[hidx];
    int32_t nx = hx + ((dir == 3u) ? 1 : ((dir == 2u) ? -1 : 0));
    int32_t ny = hy + ((dir == 1u) ? 1 : ((dir == 0u) ? -1 : 0));

    uint16_t ep_len = s->ep_len + 1u;
    uint16_t starve = s->steps_since_food + 1u;
    s->ep_len = ep_len;
    s->steps_since_food = starve;
    float rew = 0.0f;
    uint8_t term = 0u;
    uint8_t trunc = 0u;

    if (nx < 0 || nx >= SNAKE_GRID || ny < 0 || ny >= SNAKE_GRID) {
        rew = -1.0f;
        term = 1u;
    } else {
        bool ate = (nx == (int32_t)s->food_x && ny == (int32_t)s->food_y);
        if (!ate) {
            uint32_t tail_idx = ((uint32_t)hidx + (uint32_t)SNAKE_CELLS + 1u - (uint32_t)s->length) % (uint32_t)SNAKE_CELLS;
            uint32_t tx = (uint32_t)s->body_x[tail_idx];
            uint32_t ty = (uint32_t)s->body_y[tail_idx];
            s->grid[ty * (uint32_t)SNAKE_GRID + tx] = 0u;
        }
        uint8_t dest = s->grid[(uint32_t)ny * (uint32_t)SNAKE_GRID + (uint32_t)nx];
        if (dest == 1u || dest == 2u) {
            rew = -1.0f;
            term = 1u;
        } else {
            s->grid[(uint32_t)hy * (uint32_t)SNAKE_GRID + (uint32_t)hx] = 1u;
            uint32_t next_head = ((uint32_t)hidx + 1u) % (uint32_t)SNAKE_CELLS;
            s->head_idx = (uint16_t)next_head;
            s->body_x[next_head] = (uint8_t)nx;
            s->body_y[next_head] = (uint8_t)ny;
            s->grid[(uint32_t)ny * (uint32_t)SNAKE_GRID + (uint32_t)nx] = 2u;
            if (ate) {
                uint16_t len = s->length + 1u;
                s->length = len;
                rew = 1.0f;
                s->steps_since_food = 0u;
                if (len >= (uint16_t)SNAKE_CELLS) {
                    term = 1u;
                } else {
                    gpu_snake_spawn_food(s, &rng);
                }
            } else if (starve >= (uint16_t)SNAKE_STARVE) {
                trunc = 1u;
            }
        }
    }

    float ep_ret = s->ep_return + rew;
    s->ep_return = ep_ret;
    rew_out[tid] = rew;
    uint8_t done = (uint8_t)(term | trunc);
    done_out[tid] = done ? 1.0f : 0.0f;

    if (done) {
        gpu_record_episode(stats, ep_ret, (float)ep_len);
        gpu_snake_reset(s, &rng);
    }
    s->rng = rng;
    gpu_snake_write_obs(s, obs_out + (size_t)tid * SNAKE_OBS_DIM);
}

// ============================================================================
// Environment 2: BREAKOUT (Continuous [0,1]x[0,1], 4x8 bricks)
// ============================================================================
static inline void gpu_breakout_write_obs(thread const BreakoutState* s, device float* obs) {
    obs[0] = s->paddle_x;
    obs[1] = s->ball_x;
    obs[2] = s->ball_y;
    obs[3] = s->ball_vx * 40.0f;
    obs[4] = s->ball_vy * 40.0f;
    for (uint32_t i = 0u; i < (uint32_t)BREAKOUT_BRICKS; ++i) {
        obs[5u + i] = (float)s->bricks[i];
    }
}

static inline void gpu_breakout_reset(thread BreakoutState* s) {
    s->paddle_x = 0.5f;
    s->ball_x = 0.35f + 0.30f * pcg32_uniform(&s->rng);
    s->ball_y = 0.55f;
    float r_vx = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.014f;
    if (r_vx >= 0.0f && r_vx < 0.005f) r_vx = 0.005f;
    else if (r_vx < 0.0f && r_vx > -0.005f) r_vx = -0.005f;
    s->ball_vx = r_vx;
    s->ball_vy = sqrt(0.022f * 0.022f - r_vx * r_vx);
    for (uint32_t i = 0u; i < (uint32_t)BREAKOUT_BRICKS; ++i) {
        s->bricks[i] = 1u;
    }
    s->bricks_left = (uint16_t)BREAKOUT_BRICKS;
    s->step = 0u;
    s->steps_since_hit = 0u;
    s->ep_return = 0.0f;
}

kernel void env_breakout_init(
    device BreakoutState*     states [[buffer(0)]],
    device float*             obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    BreakoutState s;
    pcg32_seed(&s.rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 1ULL);
    gpu_breakout_reset(&s);
    gpu_breakout_write_obs(&s, obs + (size_t)tid * BREAKOUT_OBS_DIM);
    states[tid] = s;
}

kernel void env_breakout_step(
    device BreakoutState*     states   [[buffer(0)]],
    device const int32_t*     actions  [[buffer(1)]],
    device float*             obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    BreakoutState s = states[tid];
    int32_t action = actions[tid];

    const float paddle_hw = 0.10f;
    const float paddle_y = 0.92f;
    const float paddle_speed = 0.035f;
    const float ball_r = 0.015f;
    const float ball_speed = 0.024f;

    if (action == 0) s.paddle_x -= paddle_speed;
    else if (action == 2) s.paddle_x += paddle_speed;
    if (s.paddle_x < paddle_hw) s.paddle_x = paddle_hw;
    if (s.paddle_x > 1.0f - paddle_hw) s.paddle_x = 1.0f - paddle_hw;

    s.step += 1u;
    s.steps_since_hit += 1u;
    float rew = 0.0f;
    uint8_t term = 0u;
    uint8_t trunc = 0u;

    for (int sub = 0; sub < 2; ++sub) {
        s.ball_x += s.ball_vx * 0.5f;
        s.ball_y += s.ball_vy * 0.5f;

        if (s.ball_x < ball_r) {
            s.ball_x = ball_r;
            s.ball_vx = fabs(s.ball_vx);
        } else if (s.ball_x > 1.0f - ball_r) {
            s.ball_x = 1.0f - ball_r;
            s.ball_vx = -fabs(s.ball_vx);
        }
        if (s.ball_y < ball_r) {
            s.ball_y = ball_r;
            s.ball_vy = fabs(s.ball_vy);
        }

        if (s.ball_vy > 0.0f &&
            s.ball_y + ball_r >= paddle_y &&
            s.ball_y - ball_r <= paddle_y + 0.03f &&
            fabs(s.ball_x - s.paddle_x) <= paddle_hw + ball_r) {
            float rel = (s.ball_x - s.paddle_x) * 10.0f;
            if (rel < -1.0f) rel = -1.0f;
            if (rel > 1.0f) rel = 1.0f;
            s.ball_vx = rel * 0.019f;
            float vy2 = ball_speed * ball_speed - s.ball_vx * s.ball_vx;
            if (vy2 < 0.0001f) vy2 = 0.0001f;
            s.ball_vy = -sqrt(vy2);
            s.ball_y = paddle_y - ball_r;
        }

        if (s.ball_y - ball_r <= 0.36f && s.ball_y + ball_r >= 0.08f) {
            bool hit = false;
            for (int r = 0; r < BREAKOUT_ROWS && !hit; ++r) {
                float by0 = 0.08f + (float)r * 0.07f;
                float by1 = by0 + 0.07f;
                for (int c = 0; c < BREAKOUT_COLS; ++c) {
                    uint32_t idx = (uint32_t)(r * BREAKOUT_COLS + c);
                    if (s.bricks[idx] == 0u) continue;
                    float bx0 = 0.04f + (float)c * 0.115f;
                    float bx1 = bx0 + 0.115f;
                    float cx = fmin(fmax(s.ball_x, bx0), bx1);
                    float cy = fmin(fmax(s.ball_y, by0), by1);
                    float ddx = s.ball_x - cx;
                    float ddy = s.ball_y - cy;
                    if (ddx * ddx + ddy * ddy <= ball_r * ball_r) {
                        s.bricks[idx] = 0u;
                        s.bricks_left -= 1u;
                        rew += 1.0f;
                        s.steps_since_hit = 0u;
                        float rel_x = fabs(s.ball_x - 0.5f * (bx0 + bx1)) * 0.035f;
                        float rel_y = fabs(s.ball_y - 0.5f * (by0 + by1)) * 0.0575f;
                        if (rel_x > rel_y) s.ball_vx = -s.ball_vx;
                        else s.ball_vy = -s.ball_vy;
                        hit = true;
                        break;
                    }
                }
            }
        }

        if (s.bricks_left == 0u) {
            rew += 5.0f;
            term = 1u;
            break;
        }
        if (s.ball_y > 1.0f + ball_r) {
            rew -= 1.0f;
            term = 1u;
            break;
        }
    }

    if (!term && (s.step >= (uint16_t)BREAKOUT_MAX_STEP || s.steps_since_hit >= 400u)) {
        trunc = 1u;
    }

    s.ep_return += rew;
    rew_out[tid] = rew;
    uint8_t done = (uint8_t)(term | trunc);
    done_out[tid] = done ? 1.0f : 0.0f;

    if (done) {
        gpu_record_episode(stats, s.ep_return, (float)s.step);
        gpu_breakout_reset(&s);
    }
    gpu_breakout_write_obs(&s, obs_out + (size_t)tid * BREAKOUT_OBS_DIM);
    states[tid] = s;
}

// ============================================================================
// Direct FP16 Observation Output Variants (Zero FP32->FP16 cast during GPU rollout!)
// Physics remains 100% FP32 IEEE identical; only observation storage is padded half
// ============================================================================
static inline void gpu_squared_write_obs_f16(thread const SquaredState* s, device half* obs) {
    obs[0]  = half(((float)s->ax * 0.1f) * 2.0f - 1.0f);
    obs[1]  = half(((float)s->ay * 0.1f) * 2.0f - 1.0f);
    obs[2]  = half(((float)s->tx * 0.1f) * 2.0f - 1.0f);
    obs[3]  = half(((float)s->ty * 0.1f) * 2.0f - 1.0f);
    obs[4]  = half((float)(s->tx - s->ax) * 0.1f);
    obs[5]  = half((float)(s->ty - s->ay) * 0.1f);
    obs[6]  = (s->tx > s->ax) ? half(1.0h) : half(0.0h);
    obs[7]  = (s->tx < s->ax) ? half(1.0h) : half(0.0h);
    obs[8]  = (s->ty > s->ay) ? half(1.0h) : half(0.0h);
    obs[9]  = (s->ty < s->ay) ? half(1.0h) : half(0.0h);
    obs[10] = half((float)s->step * (1.0f / (float)SQUARED_MAX_STEP));
    int32_t dx = s->tx - s->ax; if (dx < 0) dx = -dx;
    int32_t dy = s->ty - s->ay; if (dy < 0) dy = -dy;
    obs[11] = half((float)(dx + dy) * 0.05f);
    obs[12] = (s->ay == 0) ? half(1.0h) : half(0.0h);
    obs[13] = (s->ay == (SQUARED_GRID - 1)) ? half(1.0h) : half(0.0h);
    obs[14] = (s->ax == 0) ? half(1.0h) : half(0.0h);
    obs[15] = (s->ax == (SQUARED_GRID - 1)) ? half(1.0h) : half(0.0h);
}

kernel void env_squared_init_f16(
    device SquaredState*      states [[buffer(0)]],
    device half*              obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    SquaredState s;
    pcg32_seed(&s.rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 1ULL);
    gpu_squared_reset(&s);
    gpu_squared_write_obs_f16(&s, obs + (size_t)tid * p.obs_dim_pad);
    states[tid] = s;
}

kernel void env_squared_step_f16(
    device SquaredState*      states   [[buffer(0)]],
    device const int32_t*     actions  [[buffer(1)]],
    device half*              obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    SquaredState s = states[tid];
    int32_t action = actions[tid];
    if (action == 0 && s.ay > 0) s.ay -= 1;
    else if (action == 1 && s.ay < (SQUARED_GRID - 1)) s.ay += 1;
    else if (action == 2 && s.ax > 0) s.ax -= 1;
    else if (action == 3 && s.ax < (SQUARED_GRID - 1)) s.ax += 1;

    s.step += 1u;
    float rew = -0.01f;
    uint8_t term = 0u, trunc = 0u;
    if (s.ax == s.tx && s.ay == s.ty) { rew += 1.0f; term = 1u; }
    else if (s.step >= SQUARED_MAX_STEP) { trunc = 1u; }

    s.ep_return += rew;
    rew_out[tid] = rew;
    uint8_t done = (uint8_t)(term | trunc);
    done_out[tid] = done ? 1.0f : 0.0f;
    if (done) {
        gpu_record_episode(stats, s.ep_return, (float)s.step);
        gpu_squared_reset(&s);
    }
    gpu_squared_write_obs_f16(&s, obs_out + (size_t)tid * p.obs_dim_pad);
    states[tid] = s;
}

static inline void gpu_snake_write_obs_f16(device const SnakeState* s, device half* obs) {
    device half4* obs4 = (device half4*)obs;
    for (uint32_t i = 0u; i < 36u; ++i) {
        uint32_t base = i * 4u;
        uint8_t c0 = s->grid[base + 0u];
        uint8_t c1 = s->grid[base + 1u];
        uint8_t c2 = s->grid[base + 2u];
        uint8_t c3 = s->grid[base + 3u];
        obs4[i]        = half4(c0 == 2u ? 1.0h : 0.0h, c1 == 2u ? 1.0h : 0.0h, c2 == 2u ? 1.0h : 0.0h, c3 == 2u ? 1.0h : 0.0h);
        obs4[36u + i]  = half4(c0 == 1u ? 1.0h : 0.0h, c1 == 1u ? 1.0h : 0.0h, c2 == 1u ? 1.0h : 0.0h, c3 == 1u ? 1.0h : 0.0h);
        obs4[72u + i]  = half4(c0 == 3u ? 1.0h : 0.0h, c1 == 3u ? 1.0h : 0.0h, c2 == 3u ? 1.0h : 0.0h, c3 == 3u ? 1.0h : 0.0h);
    }
    uint8_t dir = s->dir;
    obs[432] = (dir == 0u) ? half(1.0h) : half(0.0h);
    obs[433] = (dir == 1u) ? half(1.0h) : half(0.0h);
    obs[434] = (dir == 2u) ? half(1.0h) : half(0.0h);
    obs[435] = (dir == 3u) ? half(1.0h) : half(0.0h);

    uint16_t hidx = s->head_idx;
    int32_t hx = (int32_t)s->body_x[hidx];
    int32_t hy = (int32_t)s->body_y[hidx];
    int32_t fx = (int32_t)s->food_x;
    int32_t fy = (int32_t)s->food_y;

    obs[436] = half((float)(fx - hx) * (1.0f / (float)SNAKE_GRID));
    obs[437] = half((float)(fy - hy) * (1.0f / (float)SNAKE_GRID));
    obs[438] = (fy < hy) ? half(1.0h) : half(0.0h);
    obs[439] = (fy > hy) ? half(1.0h) : half(0.0h);
    obs[440] = (fx < hx) ? half(1.0h) : half(0.0h);
    obs[441] = (fx > hx) ? half(1.0h) : half(0.0h);

    uint8_t up_occ = (hy == 0) ? 1u : s->grid[(hy - 1) * SNAKE_GRID + hx];
    uint8_t dn_occ = (hy == (SNAKE_GRID - 1)) ? 1u : s->grid[(hy + 1) * SNAKE_GRID + hx];
    uint8_t lf_occ = (hx == 0) ? 1u : s->grid[hy * SNAKE_GRID + (hx - 1)];
    uint8_t rt_occ = (hx == (SNAKE_GRID - 1)) ? 1u : s->grid[hy * SNAKE_GRID + (hx + 1)];

    obs[442] = (up_occ == 1u || up_occ == 2u) ? half(1.0h) : half(0.0h);
    obs[443] = (dn_occ == 1u || dn_occ == 2u) ? half(1.0h) : half(0.0h);
    obs[444] = (lf_occ == 1u || lf_occ == 2u) ? half(1.0h) : half(0.0h);
    obs[445] = (rt_occ == 1u || rt_occ == 2u) ? half(1.0h) : half(0.0h);
    obs[446] = half((float)s->length * (1.0f / (float)SNAKE_CELLS));
    obs[447] = half((float)s->steps_since_food * (1.0f / (float)SNAKE_STARVE));
}

kernel void env_snake_init_f16(
    device SnakeState*        states [[buffer(0)]],
    device half*              obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    device SnakeState* s = &states[tid];
    Pcg32 rng;
    pcg32_seed(&rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 1ULL);
    gpu_snake_reset(s, &rng);
    s->rng = rng;
    gpu_snake_write_obs_f16(s, obs + (size_t)tid * p.obs_dim_pad);
}

kernel void env_snake_step_f16(
    device SnakeState*        states   [[buffer(0)]],
    device const int32_t*     actions  [[buffer(1)]],
    device half*              obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    device SnakeState* s = &states[tid];
    Pcg32 rng = s->rng;
    uint8_t act = (uint8_t)(actions[tid] & 3);
    uint8_t dir = s->dir;
    if ((act ^ dir) != 1u) { dir = act; s->dir = dir; }

    uint16_t hidx = s->head_idx;
    int32_t hx = (int32_t)s->body_x[hidx];
    int32_t hy = (int32_t)s->body_y[hidx];
    int32_t nx = hx + ((dir == 3u) ? 1 : ((dir == 2u) ? -1 : 0));
    int32_t ny = hy + ((dir == 1u) ? 1 : ((dir == 0u) ? -1 : 0));

    uint16_t ep_len = s->ep_len + 1u;
    uint16_t starve = s->steps_since_food + 1u;
    s->ep_len = ep_len;
    s->steps_since_food = starve;
    float rew = 0.0f;
    uint8_t term = 0u, trunc = 0u;

    if (nx < 0 || nx >= SNAKE_GRID || ny < 0 || ny >= SNAKE_GRID) {
        rew = -1.0f; term = 1u;
    } else {
        bool ate = (nx == (int32_t)s->food_x && ny == (int32_t)s->food_y);
        if (!ate) {
            uint32_t tail_idx = ((uint32_t)hidx + (uint32_t)SNAKE_CELLS + 1u - (uint32_t)s->length) % (uint32_t)SNAKE_CELLS;
            s->grid[(uint32_t)s->body_y[tail_idx] * (uint32_t)SNAKE_GRID + (uint32_t)s->body_x[tail_idx]] = 0u;
        }
        uint8_t dest = s->grid[(uint32_t)ny * (uint32_t)SNAKE_GRID + (uint32_t)nx];
        if (dest == 1u || dest == 2u) {
            rew = -1.0f; term = 1u;
        } else {
            s->grid[(uint32_t)hy * (uint32_t)SNAKE_GRID + (uint32_t)hx] = 1u;
            uint32_t next_head = ((uint32_t)hidx + 1u) % (uint32_t)SNAKE_CELLS;
            s->head_idx = (uint16_t)next_head;
            s->body_x[next_head] = (uint8_t)nx;
            s->body_y[next_head] = (uint8_t)ny;
            s->grid[(uint32_t)ny * (uint32_t)SNAKE_GRID + (uint32_t)nx] = 2u;
            if (ate) {
                uint16_t len = s->length + 1u;
                s->length = len; rew = 1.0f; s->steps_since_food = 0u;
                if (len >= (uint16_t)SNAKE_CELLS) term = 1u;
                else gpu_snake_spawn_food(s, &rng);
            } else if (starve >= (uint16_t)SNAKE_STARVE) {
                trunc = 1u;
            }
        }
    }

    float ep_ret = s->ep_return + rew;
    s->ep_return = ep_ret;
    rew_out[tid] = rew;
    uint8_t done = (uint8_t)(term | trunc);
    done_out[tid] = done ? 1.0f : 0.0f;
    if (done) {
        gpu_record_episode(stats, ep_ret, (float)ep_len);
        gpu_snake_reset(s, &rng);
    }
    s->rng = rng;
    gpu_snake_write_obs_f16(s, obs_out + (size_t)tid * p.obs_dim_pad);
}

static inline void gpu_breakout_write_obs_f16(thread const BreakoutState* s, device half* obs, uint32_t obs_dim_pad) {
    obs[0] = half(s->paddle_x);
    obs[1] = half(s->ball_x);
    obs[2] = half(s->ball_y);
    obs[3] = half(s->ball_vx * 40.0f);
    obs[4] = half(s->ball_vy * 40.0f);
    for (uint32_t i = 0u; i < (uint32_t)BREAKOUT_BRICKS; ++i) {
        obs[5u + i] = s->bricks[i] ? half(1.0h) : half(0.0h);
    }
    for (uint32_t i = BREAKOUT_OBS_DIM; i < obs_dim_pad; ++i) {
        obs[i] = half(0.0h);
    }
}

kernel void env_breakout_init_f16(
    device BreakoutState*     states [[buffer(0)]],
    device half*              obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    BreakoutState s;
    pcg32_seed(&s.rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 1ULL);
    gpu_breakout_reset(&s);
    gpu_breakout_write_obs_f16(&s, obs + (size_t)tid * p.obs_dim_pad, p.obs_dim_pad);
    states[tid] = s;
}

kernel void env_breakout_step_f16(
    device BreakoutState*     states   [[buffer(0)]],
    device const int32_t*     actions  [[buffer(1)]],
    device half*              obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    BreakoutState s = states[tid];
    int32_t action = actions[tid];

    const float paddle_hw = 0.10f;
    const float paddle_y = 0.92f;
    const float paddle_speed = 0.035f;
    const float ball_r = 0.015f;
    const float ball_speed = 0.024f;

    if (action == 0) s.paddle_x -= paddle_speed;
    else if (action == 2) s.paddle_x += paddle_speed;
    if (s.paddle_x < paddle_hw) s.paddle_x = paddle_hw;
    if (s.paddle_x > 1.0f - paddle_hw) s.paddle_x = 1.0f - paddle_hw;

    s.step += 1u;
    s.steps_since_hit += 1u;
    float rew = 0.0f;
    uint8_t term = 0u, trunc = 0u;

    for (int sub = 0; sub < 2; ++sub) {
        s.ball_x += s.ball_vx * 0.5f;
        s.ball_y += s.ball_vy * 0.5f;

        if (s.ball_x < ball_r) { s.ball_x = ball_r; s.ball_vx = fabs(s.ball_vx); }
        else if (s.ball_x > 1.0f - ball_r) { s.ball_x = 1.0f - ball_r; s.ball_vx = -fabs(s.ball_vx); }
        if (s.ball_y < ball_r) { s.ball_y = ball_r; s.ball_vy = fabs(s.ball_vy); }

        if (s.ball_vy > 0.0f &&
            s.ball_y + ball_r >= paddle_y &&
            s.ball_y - ball_r <= paddle_y + 0.03f &&
            fabs(s.ball_x - s.paddle_x) <= paddle_hw + ball_r) {
            float rel = (s.ball_x - s.paddle_x) * 10.0f;
            if (rel < -1.0f) rel = -1.0f;
            if (rel > 1.0f) rel = 1.0f;
            s.ball_vx = rel * 0.019f;
            float vy2 = ball_speed * ball_speed - s.ball_vx * s.ball_vx;
            if (vy2 < 0.0001f) vy2 = 0.0001f;
            s.ball_vy = -sqrt(vy2);
            s.ball_y = paddle_y - ball_r;
        }

        if (s.ball_y - ball_r <= 0.36f && s.ball_y + ball_r >= 0.08f) {
            bool hit = false;
            for (int r = 0; r < BREAKOUT_ROWS && !hit; ++r) {
                float by0 = 0.08f + (float)r * 0.07f;
                float by1 = by0 + 0.07f;
                for (int c = 0; c < BREAKOUT_COLS; ++c) {
                    uint32_t idx = (uint32_t)(r * BREAKOUT_COLS + c);
                    if (s.bricks[idx] == 0u) continue;
                    float bx0 = 0.04f + (float)c * 0.115f;
                    float bx1 = bx0 + 0.115f;
                    float cx = fmin(fmax(s.ball_x, bx0), bx1);
                    float cy = fmin(fmax(s.ball_y, by0), by1);
                    float ddx = s.ball_x - cx;
                    float ddy = s.ball_y - cy;
                    if (ddx * ddx + ddy * ddy <= ball_r * ball_r) {
                        s.bricks[idx] = 0u;
                        s.bricks_left -= 1u;
                        rew += 1.0f;
                        s.steps_since_hit = 0u;
                        float rel_x = fabs(s.ball_x - 0.5f * (bx0 + bx1)) * 0.035f;
                        float rel_y = fabs(s.ball_y - 0.5f * (by0 + by1)) * 0.0575f;
                        if (rel_x > rel_y) s.ball_vx = -s.ball_vx;
                        else s.ball_vy = -s.ball_vy;
                        hit = true;
                        break;
                    }
                }
            }
        }

        if (s.bricks_left == 0u) { rew += 5.0f; term = 1u; break; }
        if (s.ball_y > 1.0f + ball_r) { rew -= 1.0f; term = 1u; break; }
    }

    if (!term && (s.step >= (uint16_t)BREAKOUT_MAX_STEP || s.steps_since_hit >= 400u)) {
        trunc = 1u;
    }

    s.ep_return += rew;
    rew_out[tid] = rew;
    uint8_t done = (uint8_t)(term | trunc);
    done_out[tid] = done ? 1.0f : 0.0f;
    if (done) {
        gpu_record_episode(stats, s.ep_return, (float)s.step);
        gpu_breakout_reset(&s);
    }
    gpu_breakout_write_obs_f16(&s, obs_out + (size_t)tid * p.obs_dim_pad, p.obs_dim_pad);
    states[tid] = s;
}
