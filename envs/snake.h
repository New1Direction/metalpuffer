#ifndef METALPUFFER_ENV_SNAKE_H
#define METALPUFFER_ENV_SNAKE_H

#include "puffer_env.h"

#ifdef __cplusplus
extern "C" {
#endif

static inline void snake_spawn_food(SnakeState* s) {
    uint32_t empty = (uint32_t)SNAKE_CELLS - (uint32_t)s->length;
    if (empty == 0u) return;
    uint32_t k = pcg32_bounded(&s->rng, empty);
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

static inline void snake_write_obs(const SnakeState* s, float* obs) {
    for (uint32_t i = 0u; i < (uint32_t)SNAKE_CELLS; ++i) {
        uint8_t c = s->grid[i];
        obs[i] = (c == 2u) ? 1.0f : 0.0f;
        obs[144u + i] = (c == 1u) ? 1.0f : 0.0f;
        obs[288u + i] = (c == 3u) ? 1.0f : 0.0f;
    }
    obs[432] = (s->dir == 0u) ? 1.0f : 0.0f;
    obs[433] = (s->dir == 1u) ? 1.0f : 0.0f;
    obs[434] = (s->dir == 2u) ? 1.0f : 0.0f;
    obs[435] = (s->dir == 3u) ? 1.0f : 0.0f;

    int32_t hx = (int32_t)s->body_x[s->head_idx];
    int32_t hy = (int32_t)s->body_y[s->head_idx];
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

static inline void snake_reset_state(SnakeState* s) {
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
    snake_spawn_food(s);
}

static inline void snake_init_one(SnakeState* s, float* obs, uint64_t seed, uint32_t env_idx) {
    pcg32_seed(&s->rng, seed + (uint64_t)env_idx * 747796405ULL + 2891336453ULL, (uint64_t)env_idx + 1ULL);
    snake_reset_state(s);
    snake_write_obs(s, obs);
}

static inline void snake_step_one(
    SnakeState* s,
    int32_t action,
    float* obs_out,
    float* rew_out,
    uint8_t* term_out,
    uint8_t* trunc_out,
    float* done_f32_out,
    EpisodeStatsBuf* stats
) {
    uint8_t act = (uint8_t)(action & 3);
    if ((act ^ s->dir) != 1u) {
        s->dir = act;
    }

    int32_t hx = (int32_t)s->body_x[s->head_idx];
    int32_t hy = (int32_t)s->body_y[s->head_idx];
    int32_t nx = hx + ((s->dir == 3u) ? 1 : ((s->dir == 2u) ? -1 : 0));
    int32_t ny = hy + ((s->dir == 1u) ? 1 : ((s->dir == 0u) ? -1 : 0));

    s->ep_len += 1u;
    s->steps_since_food += 1u;
    float rew = 0.0f;
    uint8_t term = 0u;
    uint8_t trunc = 0u;

    if (nx < 0 || nx >= SNAKE_GRID || ny < 0 || ny >= SNAKE_GRID) {
        rew = -1.0f;
        term = 1u;
    } else {
        int ate = (nx == (int32_t)s->food_x && ny == (int32_t)s->food_y);
        if (!ate) {
            uint32_t tail_idx = ((uint32_t)s->head_idx + (uint32_t)SNAKE_CELLS + 1u - (uint32_t)s->length) % (uint32_t)SNAKE_CELLS;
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
            uint32_t next_head = ((uint32_t)s->head_idx + 1u) % (uint32_t)SNAKE_CELLS;
            s->head_idx = (uint16_t)next_head;
            s->body_x[next_head] = (uint8_t)nx;
            s->body_y[next_head] = (uint8_t)ny;
            s->grid[(uint32_t)ny * (uint32_t)SNAKE_GRID + (uint32_t)nx] = 2u;
            if (ate) {
                s->length += 1u;
                rew = 1.0f;
                s->steps_since_food = 0u;
                if (s->length >= (uint16_t)SNAKE_CELLS) {
                    term = 1u;
                } else {
                    snake_spawn_food(s);
                }
            } else if (s->steps_since_food >= (uint16_t)SNAKE_STARVE) {
                trunc = 1u;
            }
        }
    }

    s->ep_return += rew;
    *rew_out = rew;
    if (term_out) *term_out = term;
    if (trunc_out) *trunc_out = trunc;
    uint8_t done = (uint8_t)(term | trunc);
    if (done_f32_out) *done_f32_out = done ? 1.0f : 0.0f;

    if (done) {
        puffer_record_episode(stats, s->ep_return, (float)s->ep_len);
        snake_reset_state(s);
    }
    snake_write_obs(s, obs_out);
}

#ifdef __cplusplus
}
#endif

#endif // METALPUFFER_ENV_SNAKE_H
