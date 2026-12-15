// @mp_env name=predator_prey obs_dim=16 action_type=discrete action_dim=5 state_bytes=32 agents_per_env=2 action_mask=1 metrics=catch_rate,survive_rate
//
// Example drop-in pure-GPU Asymmetric 1v1 Tag / Predator vs Prey (--env-metal + --num-policies 2)
// Designed for Heterogeneous Multi-Policy Co-Evolution:
//   - Seat 0 (tid)     = Predator (Policy 0): chases Prey; cooldown-gated LUNGE (act 4), +3.0 on catch.
//   - Seat 1 (M + tid) = Prey     (Policy 1): evades Predator around central pillar; cooldown-gated
//                        EVADE BURST (act 4), +0.015/step survival + +2.0 full survival, -3.0 if caught.
//   - Action Masking: Special ability (act 4) is masked illegal while on cooldown!
//   - Live RGBA Visual Debugger (`mp_env_render`): 64x64 live arena frame for --web & --record-eval!
//
// Co-evolve 2 distinct policies on GPU:
//   ./metalpuffer --env-metal examples/gpu_predator_prey.metal --num-policies 2 --num-envs 4096 \
//       --bptt 32 --epochs 1 --obs-rms --symlog --total-steps 16000000 --save tag.ckpt
// Head-to-head eval + Replay Inspector (Predator = tag.ckpt vs Prey = tag.ckpt.p1):
//   ./metalpuffer --env-metal examples/gpu_predator_prey.metal --eval tag.ckpt --eval-opp tag.ckpt.p1 \
//       --episodes 500 --record-eval tag_replay.html

struct TagState {
    Pcg32    rng;      // 16 bytes
    float    x[2];     //  8 bytes (0 = Predator, 1 = Prey)
    float    y[2];     //  8 bytes
    float    vx[2];    //  8 bytes
    float    vy[2];    //  8 bytes
    uint16_t cd[2];    //  4 bytes
    uint16_t step;     //  2 bytes
    uint16_t pad0;     //  2 bytes
    float    ep_ret0;  //  4 bytes (Predator episodic return)
    float    pad1;     //  4 bytes -> total 64 bytes (32 bytes / agent)
};

static inline void tag_reset(thread TagState* s) {
    float ang = pcg32_uniform(&s->rng) * 6.2831853f;
    float r0  = 0.55f + pcg32_uniform(&s->rng) * 0.25f;
    float r1  = 0.55f + pcg32_uniform(&s->rng) * 0.25f;
    s->x[0] =  cos(ang) * r0;
    s->y[0] =  sin(ang) * r0;
    s->x[1] = -cos(ang) * r1;
    s->y[1] = -sin(ang) * r1;
    s->vx[0] = 0.0f; s->vy[0] = 0.0f;
    s->vx[1] = 0.0f; s->vy[1] = 0.0f;
    s->cd[0] = 0u;   s->cd[1] = 0u;
    s->step  = 0u;
    s->pad0  = 0u;
    s->ep_ret0 = 0.0f;
    s->pad1  = 0.0f;
}

static inline void tag_write_obs_mask(
    thread const TagState* s,
    device mp_obs_t*       obs,
    device uint8_t*        masks,
    uint32_t               a0,
    uint32_t               a1,
    constant EnvKernelParams& p
) {
    uint32_t aids[2] = {a0, a1};
    float sep = sqrt((s->x[1] - s->x[0]) * (s->x[1] - s->x[0]) + (s->y[1] - s->y[0]) * (s->y[1] - s->y[0]));
    float sfrac = (float)s->step / 128.0f;

    for (uint32_t k = 0u; k < 2u; ++k) {
        uint32_t o   = 1u - k;
        uint32_t aid = aids[k];
        float r_self = sqrt(s->x[k] * s->x[k] + s->y[k] * s->y[k]);
        mp_write_obs(obs, aid, p,  0u, s->x[k]);
        mp_write_obs(obs, aid, p,  1u, s->y[k]);
        mp_write_obs(obs, aid, p,  2u, s->vx[k] * 6.0f);
        mp_write_obs(obs, aid, p,  3u, s->vy[k] * 6.0f);
        mp_write_obs(obs, aid, p,  4u, s->x[o] - s->x[k]);
        mp_write_obs(obs, aid, p,  5u, s->y[o] - s->y[k]);
        mp_write_obs(obs, aid, p,  6u, s->vx[o] * 6.0f);
        mp_write_obs(obs, aid, p,  7u, s->vy[o] * 6.0f);
        mp_write_obs(obs, aid, p,  8u, sep);
        mp_write_obs(obs, aid, p,  9u, r_self);
        mp_write_obs(obs, aid, p, 10u, (float)s->cd[k] / 14.0f);
        mp_write_obs(obs, aid, p, 11u, (float)s->cd[o] / 14.0f);
        mp_write_obs(obs, aid, p, 12u, (s->cd[k] == 0u) ? 1.0f : 0.0f);
        mp_write_obs(obs, aid, p, 13u, (k == 0u) ? -1.0f : 1.0f); // role id: -1=Predator, +1=Prey
        mp_write_obs(obs, aid, p, 14u, sfrac);
        mp_write_obs(obs, aid, p, 15u, 1.0f - max(fabs(s->x[k]), fabs(s->y[k])));
        mp_zero_obs_pad(obs, aid, p);

        mp_write_mask(masks, aid, p, 0u, 1u);
        mp_write_mask(masks, aid, p, 1u, 1u);
        mp_write_mask(masks, aid, p, 2u, 1u);
        mp_write_mask(masks, aid, p, 3u, 1u);
        mp_write_mask(masks, aid, p, 4u, (s->cd[k] == 0u) ? 1u : 0u);
    }
}

kernel void mp_env_init(
    device TagState*          states [[buffer(0)]],
    device mp_obs_t*          obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    device uint8_t*           masks  [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint32_t M = p.num_envs >> 1u;
    if (tid >= M) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    TagState s;
    pcg32_seed(&s.rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 919ULL);
    tag_reset(&s);
    tag_write_obs_mask(&s, obs, masks, tid, M + tid, p);
    states[tid] = s;
}

kernel void mp_env_step(
    device TagState*          states   [[buffer(0)]],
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
    TagState s = states[tid];
    int32_t act[2] = { actions[a0], actions[a1] };

    float prev_sep = sqrt((s.x[1] - s.x[0]) * (s.x[1] - s.x[0]) + (s.y[1] - s.y[0]) * (s.y[1] - s.y[0]));

    // Asymmetric physics: Predator has strong lunge; Prey is agile with quicker evade burst around pillar
    for (uint32_t k = 0u; k < 2u; ++k) {
        uint32_t o = 1u - k;
        float accel = (k == 0u) ? 0.024f : 0.025f;
        float ax = 0.0f, ay = 0.0f;
        bool used_cd = false;
        if (act[k] == 0)      ay = -accel;
        else if (act[k] == 1) ay =  accel;
        else if (act[k] == 2) ax = -accel;
        else if (act[k] == 3) ax =  accel;
        else if (act[k] == 4 && s.cd[k] == 0u) {
            float dx = s.x[o] - s.x[k];
            float dy = s.y[o] - s.y[k];
            float d  = max(sqrt(dx * dx + dy * dy), 1e-4f);
            float sgn = (k == 0u) ? 1.0f : -1.0f; // Predator lunges IN; Prey bursts AWAY
            float imp = (k == 0u) ? 0.092f : 0.096f;
            ax = sgn * (dx / d) * imp;
            ay = sgn * (dy / d) * imp;
            s.cd[k] = (k == 0u) ? 14u : 11u;
            used_cd = true;
        }
        if (!used_cd && s.cd[k] > 0u) s.cd[k] -= 1u;

        float drag = (k == 0u) ? 0.87f : 0.865f;
        s.vx[k] = s.vx[k] * drag + ax;
        s.vy[k] = s.vy[k] * drag + ay;
        s.x[k] += s.vx[k];
        s.y[k] += s.vy[k];

        // Arena walls [-0.95, 0.95]
        if (s.x[k] < -0.95f) { s.x[k] = -0.95f; s.vx[k] *= -0.4f; }
        if (s.x[k] >  0.95f) { s.x[k] =  0.95f; s.vx[k] *= -0.4f; }
        if (s.y[k] < -0.95f) { s.y[k] = -0.95f; s.vy[k] *= -0.4f; }
        if (s.y[k] >  0.95f) { s.y[k] =  0.95f; s.vy[k] *= -0.4f; }

        // Central circular obstacle pillar (radius 0.24)
        float pr = sqrt(s.x[k] * s.x[k] + s.y[k] * s.y[k]);
        if (pr < 0.24f) {
            float nx = (pr > 1e-4f) ? (s.x[k] / pr) : 1.0f;
            float ny = (pr > 1e-4f) ? (s.y[k] / pr) : 0.0f;
            s.x[k] = nx * 0.24f;
            s.y[k] = ny * 0.24f;
            float vn = s.vx[k] * nx + s.vy[k] * ny;
            if (vn < 0.0f) { s.vx[k] -= 1.4f * vn * nx; s.vy[k] -= 1.4f * vn * ny; }
        }
    }

    s.step += 1u;
    float sep = sqrt((s.x[1] - s.x[0]) * (s.x[1] - s.x[0]) + (s.y[1] - s.y[0]) * (s.y[1] - s.y[0]));
    bool caught  = (sep < 0.18f);
    bool timeout = (!caught && s.step >= 128u);
    bool done    = caught || timeout;

    float d_sep = prev_sep - sep;
    float rew0 = 0.45f * d_sep - 0.008f; // Predator: close distance quickly
    float rew1 = -0.35f * d_sep + 0.012f; // Prey: maintain separation & survive
    if (caught) {
        rew0 += 3.0f;
        rew1 -= 3.0f;
    } else if (timeout) {
        rew0 -= 1.0f;
        rew1 += 2.0f;
    }

    s.ep_ret0 += rew0;
    rew_out[a0]  = rew0;
    rew_out[a1]  = rew1;
    done_out[a0] = done ? 1.0f : 0.0f;
    done_out[a1] = done ? 1.0f : 0.0f;

    if (done) {
        gpu_record_episode_m(stats, s.ep_ret0, (float)s.step, caught ? 1.0f : 0.0f, timeout ? 1.0f : 0.0f, 0.0f, 0.0f);
        tag_reset(&s);
    }
    tag_write_obs_mask(&s, obs_out, mask_out, a0, a1, p);
    states[tid] = s;
}

kernel void mp_env_render(
    device const TagState*    states [[buffer(0)]],
    device uchar4*            rgba   [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.render_w || gid.y >= p.render_h) return;
    TagState s = states[0];
    float wx = ((float)gid.x + 0.5f) / (float)p.render_w * 2.0f - 1.0f;
    float wy = ((float)gid.y + 0.5f) / (float)p.render_h * 2.0f - 1.0f;

    uchar4 col = uchar4(14, 20, 32, 255);
    if (fabs(wx) > 0.94f || fabs(wy) > 0.94f) col = uchar4(51, 65, 85, 255);

    // Central pillar obstacle
    float pr = sqrt(wx * wx + wy * wy);
    if (pr < 0.24f) col = (pr > 0.20f) ? uchar4(148, 163, 184, 255) : uchar4(71, 85, 105, 255);

    // Predator (crimson / orange) vs Prey (emerald / mint)
    float d0 = sqrt((wx - s.x[0]) * (wx - s.x[0]) + (wy - s.y[0]) * (wy - s.y[0]));
    float d1 = sqrt((wx - s.x[1]) * (wx - s.x[1]) + (wy - s.y[1]) * (wy - s.y[1]));
    if (d0 < 0.10f) col = (s.cd[0] == 0u) ? uchar4(251, 113, 133, 255) : uchar4(225, 29, 72, 255);
    if (d1 < 0.09f) col = (s.cd[1] == 0u) ? uchar4(110, 231, 183, 255) : uchar4(16, 185, 129, 255);

    rgba[gid.y * p.render_w + gid.x] = col;
}
