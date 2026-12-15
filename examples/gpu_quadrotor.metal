// @mp_env name=quadrotor obs_dim=12 action_type=continuous_tanh action_dim=2 state_bytes=80 metrics=waypoints,alive_rate
//
// Pure-GPU Metal Environment Plugin: 2D Planar Quadrotor Hover & Waypoint Racing
// Real rigid-body dynamics: gravity (9.81 m/s^2), pitch angle/omega, dual-rotor differential thrust,
// aerodynamic drag, bounded tanh-squashed continuous controls, and curriculum wind gusts!
//
// Train with Adaptive-KL + Tanh-Squashed Gaussian + obs_rms + Symlog + Auto-Curriculum + Auto-Save Best:
//   ./metalpuffer --env-metal examples/gpu_quadrotor.metal --arch mlp --layers 1 --hidden 128 \
//       --num-envs 4096 --bptt 32 --obs-rms --symlog --squash-actions --target-kl 0.015 \
//       --curriculum waypoints --curr-target 2.5 --curr-step 0.25 \
//       --total-steps 24000000 --save-best quad_best.ckpt --log quad.jsonl --export-infer quad.mpw
// Eval + Replay Inspector at max wind difficulty:
//   ./metalpuffer --env-metal examples/gpu_quadrotor.metal --eval quad_best.ckpt --difficulty 1.0 --episodes 500 --record-eval quad_replay.html

#define QUAD_MAX_STEPS 256u

struct QuadrotorState {
    Pcg32    rng;       // 16B
    float    x, y;      //  8B -> 24B
    float    vx, vy;    //  8B -> 32B
    float    theta;     //  4B -> 36B
    float    omega;     //  4B -> 40B
    float    tx, ty;    //  8B -> 48B
    float    wx, wy;    //  8B -> 56B (wind gust accel)
    float    ep_return; //  4B -> 60B
    uint32_t step;      //  4B -> 64B
    uint32_t waypoints; //  4B -> 68B
    uint32_t crashed;   //  4B -> 72B
    float    u_left;    //  4B -> 76B (last left rotor throttle [0..1] for render)
    float    u_right;   //  4B -> 80B (last right rotor throttle [0..1] for render)
};

static inline void quad_spawn_waypoint(thread QuadrotorState* s) {
    for (uint32_t tries = 0u; tries < 6u; ++tries) {
        float nx = pcg32_uniform(&s->rng) * 2.0f - 1.0f;
        float ny = pcg32_uniform(&s->rng) * 1.4f - 0.7f;
        float d = sqrt((nx - s->x) * (nx - s->x) + (ny - s->y) * (ny - s->y));
        if (d > 0.45f) { s->tx = nx; s->ty = ny; return; }
    }
    s->tx = -s->x * 0.6f;
    s->ty = -s->y * 0.6f;
}

static inline void quad_reset(thread QuadrotorState* s, float difficulty) {
    float diff = clamp(difficulty, 0.0f, 1.0f);
    s->x = pcg32_uniform(&s->rng) * 1.2f - 0.6f;
    s->y = pcg32_uniform(&s->rng) * 0.8f - 0.4f;
    s->vx = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * (0.25f + 0.35f * diff);
    s->vy = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * (0.25f + 0.35f * diff);
    s->theta = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * (0.12f + 0.25f * diff);
    s->omega = 0.0f;
    s->wx = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * (2.6f * diff);
    s->wy = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * (1.2f * diff);
    quad_spawn_waypoint(s);
    s->ep_return = 0.0f;
    s->step = 0u;
    s->waypoints = 0u;
    s->crashed = 0u;
    s->u_left = 0.45f;
    s->u_right = 0.45f;
}

static inline void quad_write_obs(thread const QuadrotorState* s, device mp_obs_t* obs, uint32_t tid, constant EnvKernelParams& p) {
    mp_write_obs(obs, tid, p, 0u,  s->x * (1.0f / 1.5f));
    mp_write_obs(obs, tid, p, 1u,  s->y * (1.0f / 1.2f));
    mp_write_obs(obs, tid, p, 2u,  s->vx * (1.0f / 3.0f));
    mp_write_obs(obs, tid, p, 3u,  s->vy * (1.0f / 3.0f));
    mp_write_obs(obs, tid, p, 4u,  sin(s->theta));
    mp_write_obs(obs, tid, p, 5u,  cos(s->theta));
    mp_write_obs(obs, tid, p, 6u,  s->omega * (1.0f / 6.0f));
    mp_write_obs(obs, tid, p, 7u,  (s->tx - s->x) * (1.0f / 1.5f));
    mp_write_obs(obs, tid, p, 8u,  (s->ty - s->y) * (1.0f / 1.2f));
    mp_write_obs(obs, tid, p, 9u,  s->wx * (1.0f / 3.0f));
    mp_write_obs(obs, tid, p, 10u, s->wy * (1.0f / 3.0f));
    mp_write_obs(obs, tid, p, 11u, p.difficulty);
    mp_zero_obs_pad(obs, tid, p);
}

kernel void mp_env_init(
    device QuadrotorState*    states [[buffer(0)]],
    device mp_obs_t*          obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    QuadrotorState s;
    pcg32_seed(&s.rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 911ULL);
    quad_reset(&s, p.difficulty);
    quad_write_obs(&s, obs, tid, p);
    states[tid] = s;
}

kernel void mp_env_step(
    device QuadrotorState*    states   [[buffer(0)]],
    device const float*       actions  [[buffer(1)]], // [num_envs, 2] in [-1, 1]
    device mp_obs_t*          obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    QuadrotorState s = states[tid];
    float a0 = clamp(actions[tid * 2u + 0u], -1.0f, 1.0f);
    float a1 = clamp(actions[tid * 2u + 1u], -1.0f, 1.0f);

    float uL = 0.5f * (a0 + 1.0f); // [0, 1]
    float uR = 0.5f * (a1 + 1.0f); // [0, 1]
    s.u_left  = uL;
    s.u_right = uR;

    float prev_dist = sqrt((s.tx - s.x) * (s.tx - s.x) + (s.ty - s.y) * (s.ty - s.y));

    const float g = 9.81f;
    const float max_thrust = 2.2f * g;
    const float torque_k   = 11.0f;
    const float dt         = 0.0125f; // 2 sub-steps -> 40 Hz control loop

    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        float thrust = 0.5f * (uL + uR) * max_thrust;
        float torque = (uL - uR) * torque_k;
        float ax = thrust * sin(s.theta) + s.wx - 0.35f * s.vx;
        float ay = thrust * cos(s.theta) - g + s.wy - 0.35f * s.vy;
        float alpha = torque - 1.35f * s.omega;
        s.vx    += ax * dt;
        s.vy    += ay * dt;
        s.omega += alpha * dt;
        s.x     += s.vx * dt;
        s.y     += s.vy * dt;
        s.theta += s.omega * dt;
    }

    float dist = sqrt((s.tx - s.x) * (s.tx - s.x) + (s.ty - s.y) * (s.ty - s.y));
    float rew = 0.05f + 2.2f * (prev_dist - dist) - 0.015f * (a0 * a0 + a1 * a1) - 0.03f * (s.theta * s.theta);

    if (dist < 0.18f) {
        rew += 4.0f;
        s.waypoints += 1u;
        quad_spawn_waypoint(&s);
    }

    s.step += 1u;
    uint8_t crashed = (fabs(s.x) > 1.5f || fabs(s.y) > 1.2f || fabs(s.theta) > 1.35f) ? 1u : 0u;
    if (crashed) {
        rew -= 5.0f;
        s.crashed = 1u;
    }

    s.ep_return += rew;
    uint8_t done = (crashed || s.step >= QUAD_MAX_STEPS) ? 1u : 0u;
    rew_out[tid]  = rew;
    done_out[tid] = done ? 1.0f : 0.0f;

    if (done) {
        float alive = (crashed == 0u) ? 1.0f : 0.0f;
        gpu_record_episode_m(stats, s.ep_return, (float)s.step, (float)s.waypoints, alive, 0.0f, 0.0f);
        quad_reset(&s, p.difficulty);
    }
    quad_write_obs(&s, obs_out, tid, p);
    states[tid] = s;
}

kernel void mp_env_render(
    device const QuadrotorState* states [[buffer(0)]],
    device uchar4*               rgba   [[buffer(1)]],
    constant EnvKernelParams&    p      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.render_w || gid.y >= p.render_h) return;
    QuadrotorState s = states[0];
    // World coordinates: x in [-1.5, 1.5], y in [-1.2, 1.2] (y up -> top of screen is +1.2)
    float wx = ((float)gid.x + 0.5f) / (float)p.render_w * 3.0f - 1.5f;
    float wy = 1.2f - ((float)gid.y + 0.5f) / (float)p.render_h * 2.4f;

    // Night sky gradient
    float gy = (float)gid.y / (float)p.render_h;
    uchar4 col = uchar4((uchar)(12 + gy * 14), (uchar)(18 + gy * 20), (uchar)(34 + gy * 24), 255);
    if ((gid.x & 7u) == 0u || (gid.y & 7u) == 0u) col = uchar4(col.x + 6, col.y + 8, col.z + 10, 255);

    // Waypoint target ring (gold)
    float dt = sqrt((wx - s.tx) * (wx - s.tx) + (wy - s.ty) * (wy - s.ty));
    if (dt < 0.18f) col = (dt > 0.12f) ? uchar4(250, 204, 21, 255) : uchar4(113, 63, 18, 255);

    // Transform pixel into quadrotor local body frame (right=+lx, up=+ly)
    float ct = cos(s.theta), st = sin(s.theta);
    float dx = wx - s.x, dy = wy - s.y;
    float lx =  dx * ct - dy * st;
    float ly =  dx * st + dy * ct;

    // Dual rotor thrust plumes beneath left (-0.18) and right (+0.18) rotors
    float fL = 0.08f + 0.28f * s.u_left;
    float fR = 0.08f + 0.28f * s.u_right;
    if (fabs(lx + 0.18f) < 0.045f && ly < 0.0f && ly > -fL) col = uchar4(251, 146, 60, 255);
    if (fabs(lx - 0.18f) < 0.045f && ly < 0.0f && ly > -fR) col = uchar4(251, 146, 60, 255);

    // Quadrotor chassis bar + central hub + rotor pods
    if (fabs(lx) < 0.22f && fabs(ly) < 0.032f) col = uchar4(226, 232, 240, 255);
    if (sqrt(lx * lx + ly * ly) < 0.065f)      col = uchar4(56, 189, 248, 255);
    if (fabs(fabs(lx) - 0.18f) < 0.055f && fabs(ly - 0.03f) < 0.025f) col = uchar4(74, 222, 128, 255);

    rgba[gid.y * p.render_w + gid.x] = col;
}
