// @mp_env name=pointmass obs_dim=8 action_type=continuous action_dim=2 state_bytes=64
//
// Example drop-in pure-GPU Metal environment plugin (--env-metal)
// Continuous 2D thruster target-tracking with random per-episode drift currents.
// Automatically runs in both --fp16 (1.5M+ SPS) and --fp32 modes via mp_obs_t!
//
// Train:
//   ./metalpuffer --env-metal examples/gpu_pointmass.metal --num-envs 4096 --bptt 32 --epochs 1 --obs-rms --total-steps 16000000 --save pm.ckpt --export-infer pm.mpw
// Eval:
//   ./metalpuffer --env-metal examples/gpu_pointmass.metal --eval pm.ckpt --episodes 500

struct PointMassState {
    Pcg32    rng;       // 16 bytes
    float    x, y;      //  8 bytes
    float    vx, vy;    //  8 bytes
    float    tx, ty;    //  8 bytes
    float    cx, cy;    //  8 bytes
    uint32_t step;      //  4 bytes
    uint32_t hits;      //  4 bytes
    float    ep_return; //  4 bytes
    float    pad0;      //  4 bytes -> total 64 bytes
};

static inline void pm_spawn_target(thread PointMassState* s) {
    s->tx = pcg32_uniform(&s->rng) * 1.6f - 0.8f;
    s->ty = pcg32_uniform(&s->rng) * 1.6f - 0.8f;
}

static inline void pm_reset(thread PointMassState* s) {
    s->x  = pcg32_uniform(&s->rng) * 1.4f - 0.7f;
    s->y  = pcg32_uniform(&s->rng) * 1.4f - 0.7f;
    s->vx = 0.0f;
    s->vy = 0.0f;
    s->cx = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.025f;
    s->cy = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.025f;
    pm_spawn_target(s);
    s->step = 0u;
    s->hits = 0u;
    s->ep_return = 0.0f;
    s->pad0 = 0.0f;
}

static inline void pm_write_obs(thread const PointMassState* s, device mp_obs_t* obs, uint32_t tid, constant EnvKernelParams& p) {
    mp_write_obs(obs, tid, p, 0u, s->x);
    mp_write_obs(obs, tid, p, 1u, s->y);
    mp_write_obs(obs, tid, p, 2u, s->vx * 5.0f);
    mp_write_obs(obs, tid, p, 3u, s->vy * 5.0f);
    mp_write_obs(obs, tid, p, 4u, s->tx - s->x);
    mp_write_obs(obs, tid, p, 5u, s->ty - s->y);
    mp_write_obs(obs, tid, p, 6u, s->cx * 25.0f);
    mp_write_obs(obs, tid, p, 7u, s->cy * 25.0f);
    mp_zero_obs_pad(obs, tid, p);
}

kernel void mp_env_init(
    device PointMassState*    states [[buffer(0)]],
    device mp_obs_t*          obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    PointMassState s;
    pcg32_seed(&s.rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 131ULL);
    pm_reset(&s);
    pm_write_obs(&s, obs, tid, p);
    states[tid] = s;
}

kernel void mp_env_step(
    device PointMassState*    states   [[buffer(0)]],
    device const float*       actions  [[buffer(1)]], // [num_envs, 2] continuous thrust
    device mp_obs_t*          obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    PointMassState s = states[tid];
    float ax = clamp(actions[tid * 2u + 0u], -1.0f, 1.0f);
    float ay = clamp(actions[tid * 2u + 1u], -1.0f, 1.0f);

    float prev_dist = sqrt((s.tx - s.x) * (s.tx - s.x) + (s.ty - s.y) * (s.ty - s.y));

    s.vx = s.vx * 0.88f + ax * 0.055f + s.cx;
    s.vy = s.vy * 0.88f + ay * 0.055f + s.cy;
    s.x  = clamp(s.x + s.vx, -1.0f, 1.0f);
    s.y  = clamp(s.y + s.vy, -1.0f, 1.0f);
    if (fabs(s.x) >= 1.0f) s.vx *= -0.3f;
    if (fabs(s.y) >= 1.0f) s.vy *= -0.3f;

    float dist = sqrt((s.tx - s.x) * (s.tx - s.x) + (s.ty - s.y) * (s.ty - s.y));
    float rew = 1.5f * (prev_dist - dist) - 0.015f * (ax * ax + ay * ay);

    if (dist < 0.14f) {
        rew += 2.0f;
        s.hits += 1u;
        pm_spawn_target(&s);
    }

    s.step += 1u;
    s.ep_return += rew;
    uint8_t done = (s.step >= 128u) ? 1u : 0u;

    rew_out[tid]  = rew;
    done_out[tid] = done ? 1.0f : 0.0f;

    if (done) {
        gpu_record_episode(stats, s.ep_return, (float)s.step);
        pm_reset(&s);
    }
    pm_write_obs(&s, obs_out, tid, p);
    states[tid] = s;
}

kernel void mp_env_render(
    device const PointMassState* states [[buffer(0)]],
    device uchar4*               rgba   [[buffer(1)]],
    constant EnvKernelParams&    p      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.render_w || gid.y >= p.render_h) return;
    PointMassState s = states[0];
    float wx = ((float)gid.x + 0.5f) / (float)p.render_w * 2.0f - 1.0f;
    float wy = ((float)gid.y + 0.5f) / (float)p.render_h * 2.0f - 1.0f;

    uchar4 col = uchar4(11, 16, 26, 255);
    if ((gid.x & 7u) == 0u || (gid.y & 7u) == 0u) col = uchar4(19, 27, 42, 255);

    float dt = sqrt((wx - s.tx) * (wx - s.tx) + (wy - s.ty) * (wy - s.ty));
    if (dt < 0.14f) col = (dt > 0.08f) ? uchar4(74, 222, 128, 255) : uchar4(22, 101, 52, 255);

    float da = sqrt((wx - s.x) * (wx - s.x) + (wy - s.y) * (wy - s.y));
    if (da < 0.08f) col = uchar4(56, 189, 248, 255);

    // Thrust / velocity tip
    float tip_x = s.x + s.vx * 2.5f;
    float tip_y = s.y + s.vy * 2.5f;
    float dtip  = sqrt((wx - tip_x) * (wx - tip_x) + (wy - tip_y) * (wy - tip_y));
    if (dtip < 0.04f) col = uchar4(251, 191, 36, 255);

    rgba[gid.y * p.render_w + gid.x] = col;
}
