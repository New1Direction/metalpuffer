#ifndef METALPUFFER_ENV_SQUARED_H
#define METALPUFFER_ENV_SQUARED_H

#include "puffer_env.h"

#ifdef __cplusplus
extern "C" {
#endif

static inline void squared_write_obs(const SquaredState* s, float* obs) {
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

static inline void squared_reset_state(SquaredState* s) {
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

static inline void squared_init_one(SquaredState* s, float* obs, uint64_t seed, uint32_t env_idx) {
    pcg32_seed(&s->rng, seed + (uint64_t)env_idx * 747796405ULL + 2891336453ULL, (uint64_t)env_idx + 1ULL);
    squared_reset_state(s);
    squared_write_obs(s, obs);
}

static inline void squared_step_one(
    SquaredState* s,
    int32_t action,
    float* obs_out,
    float* rew_out,
    uint8_t* term_out,
    uint8_t* trunc_out,
    float* done_f32_out,
    EpisodeStatsBuf* stats
) {
    if (action == 0 && s->ay > 0) s->ay -= 1;
    else if (action == 1 && s->ay < (SQUARED_GRID - 1)) s->ay += 1;
    else if (action == 2 && s->ax > 0) s->ax -= 1;
    else if (action == 3 && s->ax < (SQUARED_GRID - 1)) s->ax += 1;

    s->step += 1u;
    float rew = -0.01f;
    uint8_t term = 0u;
    uint8_t trunc = 0u;

    if (s->ax == s->tx && s->ay == s->ty) {
        rew += 1.0f;
        term = 1u;
    } else if (s->step >= SQUARED_MAX_STEP) {
        trunc = 1u;
    }

    s->ep_return += rew;
    *rew_out = rew;
    if (term_out) *term_out = term;
    if (trunc_out) *trunc_out = trunc;
    uint8_t done = (uint8_t)(term | trunc);
    if (done_f32_out) *done_f32_out = done ? 1.0f : 0.0f;

    if (done) {
        puffer_record_episode(stats, s->ep_return, (float)s->step);
        squared_reset_state(s);
    }
    squared_write_obs(s, obs_out);
}

#ifdef __cplusplus
}
#endif

#endif // METALPUFFER_ENV_SQUARED_H
