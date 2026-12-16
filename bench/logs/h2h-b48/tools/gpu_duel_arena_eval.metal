// @mp_env name=duel_arena obs_dim=14 action_type=discrete action_dim=5 state_bytes=32 agents_per_env=2 action_mask=1 metrics=win_rate,ko_rate,seat0_win,seat0_loss
//
// Example drop-in pure-GPU 1v1 Competitive Arena (--env-metal + --self-play)
// "Sumo Dash Arena":
//   - Two gladiators battle on a slippery circular ring that shrinks over time.
//   - Actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=DASH (12-step cooldown, masked illegal while cooling down!).
//   - Seat 0 (tid) = Learner, Seat 1 (M + tid) = Opponent from PFSP Self-Play Pool.
//   - Streams live `win_rate` and `ko_rate` custom metrics + live Learner Elo!
//
// Train with PFSP Self-Play League:
//   ./metalpuffer --env-metal examples/gpu_duel_arena.metal --self-play --num-envs 4096 --bptt 32 --epochs 1 --obs-rms --symlog --total-steps 16000000 --save duel.ckpt --export-infer duel.json
// Evaluate vs untrained baseline (or head-to-head with --eval-opp):
//   ./metalpuffer --env-metal examples/gpu_duel_arena.metal --self-play --eval duel.ckpt --episodes 500

struct DuelState {
    Pcg32    rng;       // 16 bytes
    float    x[2];      //  8 bytes
    float    y[2];      //  8 bytes
    float    vx[2];     //  8 bytes
    float    vy[2];     //  8 bytes
    uint16_t cd[2];     //  4 bytes
    uint16_t step;      //  2 bytes
    uint16_t pad0;      //  2 bytes
    float    ep_ret0;   //  4 bytes
    float    pad1;      //  4 bytes -> total 64 bytes (32 bytes/agent)
};

static inline float duel_ring_radius(uint16_t step) {
    if (step <= 48u) return 1.0f;
    float frac = min(1.0f, (float)(step - 48u) / 80.0f);
    return 1.0f - 0.45f * frac;
}

static inline void duel_reset(thread DuelState* s) {
    float ang = pcg32_uniform(&s->rng) * 6.2831853f;
    float rad = 0.35f + pcg32_uniform(&s->rng) * 0.25f;
    float ca = cos(ang), sa = sin(ang);
    s->x[0] =  ca * rad; s->y[0] =  sa * rad;
    s->x[1] = -ca * rad; s->y[1] = -sa * rad;
    s->vx[0] = 0.0f; s->vy[0] = 0.0f;
    s->vx[1] = 0.0f; s->vy[1] = 0.0f;
    s->cd[0] = 0u;   s->cd[1] = 0u;
    s->step = 0u;
    s->pad0 = 0u;
    s->ep_ret0 = 0.0f;
    s->pad1 = 0.0f;
}

static inline void duel_write_obs_and_mask(
    thread const DuelState* s,
    device mp_obs_t*        obs,
    device uint8_t*         masks,
    uint32_t                a0,
    uint32_t                a1,
    constant EnvKernelParams& p
) {
    float ring_r = duel_ring_radius(s->step);
    float r0 = sqrt(s->x[0] * s->x[0] + s->y[0] * s->y[0]);
    float r1 = sqrt(s->x[1] * s->x[1] + s->y[1] * s->y[1]);
    uint32_t aids[2] = {a0, a1};
    float rs[2] = {r0, r1};

    for (uint32_t k = 0u; k < 2u; ++k) {
        uint32_t o = 1u - k;
        uint32_t aid = aids[k];
        mp_write_obs(obs, aid, p,  0u, s->x[k]);
        mp_write_obs(obs, aid, p,  1u, s->y[k]);
        mp_write_obs(obs, aid, p,  2u, s->vx[k] * 6.0f);
        mp_write_obs(obs, aid, p,  3u, s->vy[k] * 6.0f);
        mp_write_obs(obs, aid, p,  4u, s->x[o] - s->x[k]);
        mp_write_obs(obs, aid, p,  5u, s->y[o] - s->y[k]);
        mp_write_obs(obs, aid, p,  6u, s->vx[o] * 6.0f);
        mp_write_obs(obs, aid, p,  7u, s->vy[o] * 6.0f);
        mp_write_obs(obs, aid, p,  8u, rs[k]);
        mp_write_obs(obs, aid, p,  9u, rs[o]);
        mp_write_obs(obs, aid, p, 10u, ring_r);
        mp_write_obs(obs, aid, p, 11u, (float)s->cd[k] / 12.0f);
        mp_write_obs(obs, aid, p, 12u, (float)s->cd[o] / 12.0f);
        mp_write_obs(obs, aid, p, 13u, (s->cd[k] == 0u) ? 1.0f : 0.0f);
        mp_zero_obs_pad(obs, aid, p);

        mp_write_mask(masks, aid, p, 0u, 1u);
        mp_write_mask(masks, aid, p, 1u, 1u);
        mp_write_mask(masks, aid, p, 2u, 1u);
        mp_write_mask(masks, aid, p, 3u, 1u);
        mp_write_mask(masks, aid, p, 4u, (s->cd[k] == 0u) ? 1u : 0u);
    }
}

kernel void mp_env_init(
    device DuelState*         states [[buffer(0)]],
    device mp_obs_t*          obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    device uint8_t*           masks  [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint32_t M = p.num_envs >> 1u;
    if (tid >= M) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    DuelState s;
    pcg32_seed(&s.rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 521ULL);
    duel_reset(&s);
    duel_write_obs_and_mask(&s, obs, masks, tid, M + tid, p);
    states[tid] = s;
}

kernel void mp_env_step(
    device DuelState*         states   [[buffer(0)]],
    device const int32_t*     actions  [[buffer(1)]],
    device mp_obs_t*          obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    device uint8_t*           mask_out [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    uint32_t M = p.num_envs >> 1u;
    if (tid >= M) return;

    uint32_t a0 = tid;
    uint32_t a1 = M + tid;
    DuelState s = states[tid];
    int32_t act[2] = { actions[a0], actions[a1] };
    bool dashing[2] = { false, false };

    // Apply movement & cooldown-gated dash impulse
    for (uint32_t k = 0u; k < 2u; ++k) {
        uint32_t o = 1u - k;
        float ax = 0.0f, ay = 0.0f;
        if (act[k] == 0)      ay = -0.022f;
        else if (act[k] == 1) ay =  0.022f;
        else if (act[k] == 2) ax = -0.022f;
        else if (act[k] == 3) ax =  0.022f;
        else if (act[k] == 4 && s.cd[k] == 0u) {
            float dx = s.x[o] - s.x[k];
            float dy = s.y[o] - s.y[k];
            float d  = max(sqrt(dx * dx + dy * dy), 1e-4f);
            ax = (dx / d) * 0.095f;
            ay = (dy / d) * 0.095f;
            s.cd[k] = 12u;
            dashing[k] = true;
        }
        if (!dashing[k] && s.cd[k] > 0u) s.cd[k] -= 1u;

        s.vx[k] = s.vx[k] * 0.89f + ax;
        s.vy[k] = s.vy[k] * 0.89f + ay;
        s.x[k] += s.vx[k];
        s.y[k] += s.vy[k];
    }

    // Elastic gladiator collision with dash knockback amplification
    float dx = s.x[1] - s.x[0];
    float dy = s.y[1] - s.y[0];
    float dist = sqrt(dx * dx + dy * dy);
    const float min_dist = 0.24f;
    if (dist < min_dist) {
        float nx = (dist > 1e-4f) ? (dx / dist) : 1.0f;
        float ny = (dist > 1e-4f) ? (dy / dist) : 0.0f;
        float overlap = 0.5f * (min_dist - dist);
        s.x[0] -= nx * overlap; s.y[0] -= ny * overlap;
        s.x[1] += nx * overlap; s.y[1] += ny * overlap;

        float rvx = s.vx[1] - s.vx[0];
        float rvy = s.vy[1] - s.vy[0];
        float vn  = rvx * nx + rvy * ny;
        if (vn < 0.0f) {
            float imp = -1.25f * vn;
            float b0 = (s.cd[0] >= 10u) ? 1.55f : 1.0f;
            float b1 = (s.cd[1] >= 10u) ? 1.55f : 1.0f;
            s.vx[0] -= nx * imp * b1; s.vy[0] -= ny * imp * b1;
            s.vx[1] += nx * imp * b0; s.vy[1] += ny * imp * b0;
        }
    }

    s.step += 1u;
    float ring_r = duel_ring_radius(s.step);
    float r0 = sqrt(s.x[0] * s.x[0] + s.y[0] * s.y[0]);
    float r1 = sqrt(s.x[1] * s.x[1] + s.y[1] * s.y[1]);

    bool out0 = (r0 > ring_r);
    bool out1 = (r1 > ring_r);
    bool done = out0 || out1 || (s.step >= 128u);

    // Zero-sum shaping + decisive KO reward
    float shape0 = 0.012f * (r1 - r0);
    float rew0 = shape0;
    float rew1 = -shape0;
    float win0 = 0.5f;
    float ko   = 0.0f;

    if (out0 && !out1) {
        rew0 -= 3.0f; rew1 += 3.0f; win0 = 0.0f; ko = 1.0f;
    } else if (out1 && !out0) {
        rew0 += 3.0f; rew1 -= 3.0f; win0 = 1.0f; ko = 1.0f;
    } else if (out0 && out1) {
        win0 = 0.5f; ko = 1.0f;
    }

    s.ep_ret0 += rew0;
    rew_out[a0]  = rew0;
    rew_out[a1]  = rew1;
    done_out[a0] = done ? 1.0f : 0.0f;
    done_out[a1] = done ? 1.0f : 0.0f;

    if (done) {
        gpu_record_episode_m(stats, s.ep_ret0, (float)s.step, win0, ko, (out1 && !out0) ? 1.0f : 0.0f, (out0 && !out1) ? 1.0f : 0.0f);
        duel_reset(&s);
    }
    duel_write_obs_and_mask(&s, obs_out, mask_out, a0, a1, p);
    states[tid] = s;
}

kernel void mp_env_render(
    device const DuelState*   states [[buffer(0)]],
    device uchar4*            rgba   [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.render_w || gid.y >= p.render_h) return;
    DuelState s = states[0];
    float wx = ((float)gid.x + 0.5f) / (float)p.render_w * 2.2f - 1.1f;
    float wy = ((float)gid.y + 0.5f) / (float)p.render_h * 2.2f - 1.1f;
    float r  = sqrt(wx * wx + wy * wy);
    float ring_r = duel_ring_radius(s.step);

    uchar4 col = uchar4(9, 13, 20, 255);
    if (r <= ring_r) {
        col = uchar4(26, 35, 50, 255);
        if (r >= ring_r - 0.045f) col = uchar4(245, 158, 11, 255);
    }

    float d0 = sqrt((wx - s.x[0]) * (wx - s.x[0]) + (wy - s.y[0]) * (wy - s.y[0]));
    float d1 = sqrt((wx - s.x[1]) * (wx - s.x[1]) + (wy - s.y[1]) * (wy - s.y[1]));
    if (d0 < 0.12f) col = (s.cd[0] == 0u) ? uchar4(125, 211, 252, 255) : uchar4(56, 189, 248, 255);
    if (d1 < 0.12f) col = (s.cd[1] == 0u) ? uchar4(249, 168, 212, 255) : uchar4(244, 114, 182, 255);

    rgba[gid.y * p.render_w + gid.x] = col;
}
