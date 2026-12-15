// Example drop-in C11 zero-copy UMA plugin for metalpuffer (--env-lib, ABI v2)
// 2-Agent Cooperative "Ocean Co-op Gather":
//   - agents_per_env = 2, MultiDiscrete [move(5), grip(2)]
//   - Action Masking: GRIP (branch 1, option 1) is masked illegal when out of cargo reach!
//   - Custom Telemetry: streams live `rescue_rate` and `coop_grip` straight to TUI & --web!
//
// Build: make examples
// Train: ./metalpuffer --env-lib examples/ocean_coop_gather.dylib --num-envs 1024 --bptt 32 --obs-rms --symlog --total-steps 4000000 --save coop.ckpt --export-infer coop.json
// Eval:  ./metalpuffer --env-lib examples/ocean_coop_gather.dylib --eval coop.ckpt --episodes 500

#include "envs/plugin_abi.h"
#include <math.h>

#define COOP_OBS_DIM   18u
#define COOP_MAX_STEP  128u
#define COOP_ACTOR_OUT 7u // 5 + 2

typedef struct {
    Pcg32    rng;
    float    ax[2];
    float    ay[2];
    uint8_t  grip[2];
    uint8_t  pad0[2];
    float    cx, cy;
    float    dx, dy;
    float    cur_x, cur_y;
    uint32_t step;
    uint32_t both_grip_steps;
    float    ep_return;
} CoopEnvState;

_Static_assert((sizeof(CoopEnvState) % 2u) == 0u, "CoopEnvState must be divisible by 2");

static inline float clampf(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline float dist2d(float x0, float y0, float x1, float y1) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    return sqrtf(dx * dx + dy * dy);
}

static void coop_reset(CoopEnvState* s) {
    uint32_t side = pcg32_bounded(&s->rng, 4u);
    float pos = pcg32_uniform(&s->rng) * 1.4f - 0.7f;
    if (side == 0u)      { s->dx = -0.82f; s->dy = pos; }
    else if (side == 1u) { s->dx =  0.82f; s->dy = pos; }
    else if (side == 2u) { s->dx = pos;    s->dy = -0.82f; }
    else                 { s->dx = pos;    s->dy =  0.82f; }

    for (int tries = 0; tries < 8; ++tries) {
        s->cx = pcg32_uniform(&s->rng) * 1.2f - 0.6f;
        s->cy = pcg32_uniform(&s->rng) * 1.2f - 0.6f;
        if (dist2d(s->cx, s->cy, s->dx, s->dy) > 0.75f) break;
    }

    for (int a = 0; a < 2; ++a) {
        s->ax[a] = pcg32_uniform(&s->rng) * 1.5f - 0.75f;
        s->ay[a] = pcg32_uniform(&s->rng) * 1.5f - 0.75f;
        s->grip[a] = 0u;
    }

    s->cur_x = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.012f;
    s->cur_y = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.012f;
    s->step = 0u;
    s->both_grip_steps = 0u;
    s->ep_return = 0.0f;
}

static void coop_write_obs_and_mask(const CoopEnvState* s, float* obs_pair, uint8_t* mask_pair) {
    float c2d_x = s->dx - s->cx;
    float c2d_y = s->dy - s->cy;
    float c_dist = dist2d(s->cx, s->cy, s->dx, s->dy);
    float sfrac = (float)s->step / (float)COOP_MAX_STEP;

    for (uint32_t a = 0; a < 2u; ++a) {
        uint32_t p = 1u - a;
        float* o = obs_pair + (size_t)a * COOP_OBS_DIM;
        float d_cargo = dist2d(s->ax[a], s->ay[a], s->cx, s->cy);
        o[0]  = s->ax[a];
        o[1]  = s->ay[a];
        o[2]  = (float)s->grip[a];
        o[3]  = s->ax[p] - s->ax[a];
        o[4]  = s->ay[p] - s->ay[a];
        o[5]  = (float)s->grip[p];
        o[6]  = s->cx - s->ax[a];
        o[7]  = s->cy - s->ay[a];
        o[8]  = c2d_x;
        o[9]  = c2d_y;
        o[10] = s->dx - s->ax[a];
        o[11] = s->dy - s->ay[a];
        o[12] = s->cur_x * 40.0f;
        o[13] = s->cur_y * 40.0f;
        o[14] = (a == 0u) ? -1.0f : 1.0f;
        o[15] = d_cargo;
        o[16] = c_dist;
        o[17] = sfrac;

        if (mask_pair) {
            uint8_t* m = mask_pair + (size_t)a * COOP_ACTOR_OUT;
            // Branch 0 (Move): all 5 directions always legal
            m[0] = 1u; m[1] = 1u; m[2] = 1u; m[3] = 1u; m[4] = 1u;
            // Branch 1 (Grip): RELEASE always legal; GRIP only legal within reach of cargo
            m[5] = 1u;
            m[6] = (d_cargo < 0.28f) ? 1u : 0u;
        }
    }
}

MPPluginSpec mp_plugin_spec(void) {
    MPPluginSpec sp;
    sp.abi_version           = MP_PLUGIN_ABI_VERSION;
    sp.name                  = "ocean_coop_gather";
    sp.obs_dim               = COOP_OBS_DIM;
    sp.action_type           = ACT_MULTIDISCRETE;
    sp.action_branches       = 2u;
    sp.branch_sizes[0]       = 5u;
    sp.branch_sizes[1]       = 2u;
    for (uint32_t i = 2u; i < MAX_ACT_BRANCHES; ++i) sp.branch_sizes[i] = 0u;
    sp.agents_per_env        = 2u;
    sp.state_bytes_per_agent = sizeof(CoopEnvState) / 2u;
    sp.has_action_mask       = 1u;
    sp.obs_c                 = 0u;
    sp.obs_h                 = 0u;
    sp.obs_w                 = 0u;
    sp.num_custom_metrics    = 2u;
    sp.metric_names[0]       = "rescue_rate";
    sp.metric_names[1]       = "coop_grip";
    sp.metric_names[2]       = NULL;
    sp.metric_names[3]       = NULL;
    return sp;
}

void mp_plugin_init(void* states, float* obs0, uint8_t* mask0, uint32_t num_agents, uint64_t seed) {
    CoopEnvState* envs = (CoopEnvState*)states;
    uint32_t num_teams = num_agents / 2u;
    for (uint32_t t = 0; t < num_teams; ++t) {
        pcg32_seed(&envs[t].rng, seed + (uint64_t)t * 747796405ULL + 2891336453ULL, (uint64_t)t + 17ULL);
        coop_reset(&envs[t]);
        coop_write_obs_and_mask(&envs[t],
                                obs0 + (size_t)(t * 2u) * COOP_OBS_DIM,
                                mask0 ? (mask0 + (size_t)(t * 2u) * COOP_ACTOR_OUT) : NULL);
    }
}

void mp_plugin_step(const PufferEnv* env, uint32_t start_agent, uint32_t count) {
    CoopEnvState* envs = (CoopEnvState*)env->state;
    uint32_t start_team = start_agent / 2u;
    uint32_t num_teams  = count / 2u;

    static const float move_dx[5] = { 0.0f,  0.0f,  0.0f, -1.0f, 1.0f };
    static const float move_dy[5] = { 0.0f, -1.0f,  1.0f,  0.0f, 0.0f };

    for (uint32_t t = start_team; t < start_team + num_teams; ++t) {
        CoopEnvState* s = &envs[t];
        uint32_t a0 = t * 2u;
        uint32_t a1 = a0 + 1u;

        float prev_c2d = dist2d(s->cx, s->cy, s->dx, s->dy);
        float prev_a2c[2] = {
            dist2d(s->ax[0], s->ay[0], s->cx, s->cy),
            dist2d(s->ax[1], s->ay[1], s->cx, s->cy)
        };

        int32_t mv[2], want_grip[2];
        for (uint32_t k = 0; k < 2u; ++k) {
            const int32_t* act = env->actions + (size_t)(a0 + k) * env->action_stride;
            mv[k]        = (act[0] >= 0 && act[0] < 5) ? act[0] : 0;
            want_grip[k] = (act[1] != 0) ? 1 : 0;
            float dc = dist2d(s->ax[k], s->ay[k], s->cx, s->cy);
            s->grip[k] = (want_grip[k] && dc < 0.28f) ? 1u : 0u;
        }

        uint32_t grippers = (uint32_t)s->grip[0] + (uint32_t)s->grip[1];
        if (grippers == 2u) s->both_grip_steps += 1u;

        float pull_x = 0.0f, pull_y = 0.0f;
        for (uint32_t k = 0; k < 2u; ++k) {
            if (s->grip[k]) {
                pull_x += move_dx[mv[k]];
                pull_y += move_dy[mv[k]];
            }
        }
        float cargo_speed = (grippers == 2u) ? 0.036f : ((grippers == 1u) ? 0.016f : 0.0f);
        s->cx = clampf(s->cx + pull_x * cargo_speed + s->cur_x, -0.95f, 0.95f);
        s->cy = clampf(s->cy + pull_y * cargo_speed + s->cur_y, -0.95f, 0.95f);

        for (uint32_t k = 0; k < 2u; ++k) {
            if (s->grip[k]) {
                float off_x = (k == 0u) ? -0.10f : 0.10f;
                s->ax[k] = clampf(s->cx + off_x, -0.98f, 0.98f);
                s->ay[k] = clampf(s->cy,         -0.98f, 0.98f);
            } else {
                s->ax[k] = clampf(s->ax[k] + move_dx[mv[k]] * 0.085f + s->cur_x * 0.5f, -0.98f, 0.98f);
                s->ay[k] = clampf(s->ay[k] + move_dy[mv[k]] * 0.085f + s->cur_y * 0.5f, -0.98f, 0.98f);
            }
        }

        s->step += 1u;
        float new_c2d = dist2d(s->cx, s->cy, s->dx, s->dy);
        float team_rew = -0.005f + 2.0f * (prev_c2d - new_c2d);
        if (grippers == 2u) team_rew += 0.015f;

        uint8_t term = 0u, trunc = 0u;
        if (new_c2d < 0.22f) {
            team_rew += 3.0f;
            term = 1u;
        } else if (s->step >= COOP_MAX_STEP) {
            trunc = 1u;
        }

        float rew_a[2];
        for (uint32_t k = 0; k < 2u; ++k) {
            float new_a2c = dist2d(s->ax[k], s->ay[k], s->cx, s->cy);
            float approach = s->grip[k] ? 0.0f : (0.25f * (prev_a2c[k] - new_a2c));
            rew_a[k] = team_rew + approach;
        }

        s->ep_return += team_rew;
        uint8_t done = (uint8_t)(term | trunc);
        float done_f = done ? 1.0f : 0.0f;

        env->rewards[a0]     = rew_a[0];
        env->rewards[a1]     = rew_a[1];
        env->terminals[a0]   = term;
        env->terminals[a1]   = term;
        env->truncations[a0] = trunc;
        env->truncations[a1] = trunc;
        env->dones_f32[a0]   = done_f;
        env->dones_f32[a1]   = done_f;

        if (done) {
            float rescue = term ? 1.0f : 0.0f;
            float coop_frac = (s->step > 0u) ? ((float)s->both_grip_steps / (float)s->step) : 0.0f;
            puffer_record_episode_m(env->stats, s->ep_return, (float)s->step, rescue, coop_frac, 0.0f, 0.0f);
            coop_reset(s);
        }
        coop_write_obs_and_mask(s,
                                env->observations + (size_t)a0 * COOP_OBS_DIM,
                                env->action_masks ? (env->action_masks + (size_t)a0 * COOP_ACTOR_OUT) : NULL);
    }
}
