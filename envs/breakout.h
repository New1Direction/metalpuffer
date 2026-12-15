#ifndef METALPUFFER_ENV_BREAKOUT_H
#define METALPUFFER_ENV_BREAKOUT_H

#include "puffer_env.h"

#ifdef __cplusplus
extern "C" {
#endif

static inline void breakout_write_obs(const BreakoutState* s, float* obs) {
    obs[0] = s->paddle_x;
    obs[1] = s->ball_x;
    obs[2] = s->ball_y;
    obs[3] = s->ball_vx * 40.0f;
    obs[4] = s->ball_vy * 40.0f;
    for (uint32_t i = 0u; i < (uint32_t)BREAKOUT_BRICKS; ++i) {
        obs[5u + i] = (float)s->bricks[i];
    }
}

static inline void breakout_reset_state(BreakoutState* s) {
    s->paddle_x = 0.5f;
    s->ball_x = 0.35f + 0.30f * pcg32_uniform(&s->rng);
    s->ball_y = 0.55f;
    float r_vx = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.014f;
    if (r_vx >= 0.0f && r_vx < 0.005f) r_vx = 0.005f;
    else if (r_vx < 0.0f && r_vx > -0.005f) r_vx = -0.005f;
    s->ball_vx = r_vx;
    s->ball_vy = sqrtf(0.022f * 0.022f - r_vx * r_vx);
    for (uint32_t i = 0u; i < (uint32_t)BREAKOUT_BRICKS; ++i) {
        s->bricks[i] = 1u;
    }
    s->bricks_left = (uint16_t)BREAKOUT_BRICKS;
    s->step = 0u;
    s->steps_since_hit = 0u;
    s->ep_return = 0.0f;
}

static inline void breakout_init_one(BreakoutState* s, float* obs, uint64_t seed, uint32_t env_idx) {
    pcg32_seed(&s->rng, seed + (uint64_t)env_idx * 747796405ULL + 2891336453ULL, (uint64_t)env_idx + 1ULL);
    breakout_reset_state(s);
    breakout_write_obs(s, obs);
}

static inline void breakout_step_one(
    BreakoutState* s,
    int32_t action,
    float* obs_out,
    float* rew_out,
    uint8_t* term_out,
    uint8_t* trunc_out,
    float* done_f32_out,
    EpisodeStatsBuf* stats
) {
    const float paddle_hw = 0.10f;
    const float paddle_y = 0.92f;
    const float paddle_speed = 0.035f;
    const float ball_r = 0.015f;
    const float ball_speed = 0.024f;

    if (action == 0) s->paddle_x -= paddle_speed;
    else if (action == 2) s->paddle_x += paddle_speed;
    if (s->paddle_x < paddle_hw) s->paddle_x = paddle_hw;
    if (s->paddle_x > 1.0f - paddle_hw) s->paddle_x = 1.0f - paddle_hw;

    s->step += 1u;
    s->steps_since_hit += 1u;
    float rew = 0.0f;
    uint8_t term = 0u;
    uint8_t trunc = 0u;

    for (int sub = 0; sub < 2; ++sub) {
        s->ball_x += s->ball_vx * 0.5f;
        s->ball_y += s->ball_vy * 0.5f;

        if (s->ball_x < ball_r) {
            s->ball_x = ball_r;
            s->ball_vx = fabsf(s->ball_vx);
        } else if (s->ball_x > 1.0f - ball_r) {
            s->ball_x = 1.0f - ball_r;
            s->ball_vx = -fabsf(s->ball_vx);
        }
        if (s->ball_y < ball_r) {
            s->ball_y = ball_r;
            s->ball_vy = fabsf(s->ball_vy);
        }

        if (s->ball_vy > 0.0f &&
            s->ball_y + ball_r >= paddle_y &&
            s->ball_y - ball_r <= paddle_y + 0.03f &&
            fabsf(s->ball_x - s->paddle_x) <= paddle_hw + ball_r) {
            float rel = (s->ball_x - s->paddle_x) * 10.0f;
            if (rel < -1.0f) rel = -1.0f;
            if (rel > 1.0f) rel = 1.0f;
            s->ball_vx = rel * 0.019f;
            float vy2 = ball_speed * ball_speed - s->ball_vx * s->ball_vx;
            if (vy2 < 0.0001f) vy2 = 0.0001f;
            s->ball_vy = -sqrtf(vy2);
            s->ball_y = paddle_y - ball_r;
        }

        if (s->ball_y - ball_r <= 0.36f && s->ball_y + ball_r >= 0.08f) {
            int hit = 0;
            for (int r = 0; r < BREAKOUT_ROWS && !hit; ++r) {
                float by0 = 0.08f + (float)r * 0.07f;
                float by1 = by0 + 0.07f;
                for (int c = 0; c < BREAKOUT_COLS; ++c) {
                    uint32_t idx = (uint32_t)(r * BREAKOUT_COLS + c);
                    if (s->bricks[idx] == 0u) continue;
                    float bx0 = 0.04f + (float)c * 0.115f;
                    float bx1 = bx0 + 0.115f;
                    float cx = fminf(fmaxf(s->ball_x, bx0), bx1);
                    float cy = fminf(fmaxf(s->ball_y, by0), by1);
                    float ddx = s->ball_x - cx;
                    float ddy = s->ball_y - cy;
                    if (ddx * ddx + ddy * ddy <= ball_r * ball_r) {
                        s->bricks[idx] = 0u;
                        s->bricks_left -= 1u;
                        rew += 1.0f;
                        s->steps_since_hit = 0u;
                        float rel_x = fabsf(s->ball_x - 0.5f * (bx0 + bx1)) * 0.035f;
                        float rel_y = fabsf(s->ball_y - 0.5f * (by0 + by1)) * 0.0575f;
                        if (rel_x > rel_y) s->ball_vx = -s->ball_vx;
                        else s->ball_vy = -s->ball_vy;
                        hit = 1;
                        break;
                    }
                }
            }
        }

        if (s->bricks_left == 0u) {
            rew += 5.0f;
            term = 1u;
            break;
        }
        if (s->ball_y > 1.0f + ball_r) {
            rew -= 1.0f;
            term = 1u;
            break;
        }
    }

    if (!term && (s->step >= (uint16_t)BREAKOUT_MAX_STEP || s->steps_since_hit >= 400u)) {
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
        breakout_reset_state(s);
    }
    breakout_write_obs(s, obs_out);
}

#ifdef __cplusplus
}
#endif

#endif // METALPUFFER_ENV_BREAKOUT_H
